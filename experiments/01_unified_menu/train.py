#!/usr/bin/env python3
"""Experiment 01: plain LM vs unified-menu decider, same size, same data, same steps.

  python train.py --mode lm   --name lm5m
  python train.py --mode menu --name menu5m

--mode lm    next-token loss only (the baseline).
--mode menu  next-token loss + unified-menu loss: one softmax over the vocabulary
             plus every prefix (length 2..span) of every menu candidate. The target
             is the longest candidate prefix that matches the true continuation, or
             the next token if none matches >= 2 tokens. The vocabulary head is the
             same in both modes, so the menu model is still a complete LM.

After training, both modes are evaluated the same way:
  1. val LM loss (next-token, vocabulary only)
  2. teacher-forced walk over held-out documents: at each step the model picks from
     its menu (menu mode) or the vocabulary (lm mode); a pick is correct if it equals
     the true continuation. Reports step accuracy, tokens per step, errors per 1k
     tokens, and the oracle's tokens per step on the same menus.
  3. free generation from held-out prompts: tokens per step, repetition, samples.
     --judge <hf model> adds perplexity under a reference model.
Results go to runs/<name>/results.json.
"""
import argparse
import functools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from menus import EOS, Vocab, build_menu, build_store, menu_array

print = functools.partial(print, flush=True)  # show progress immediately even when piped to tee


# ----------------------------------------------------------------- model

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.heads = heads

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class Decider(nn.Module):
    def __init__(self, vocab, d, layers, heads, ctx, span):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        # candidate encoder: position-aware mean of prefix embeddings + length, then a projection
        self.cpos = nn.Parameter(torch.zeros(span, d))
        self.clen = nn.Embedding(span + 1, d)
        self.cproj = nn.Linear(d, d)
        # extra capacity for the option head (residual MLPs, zero-initialised so they start as identity)
        self.copt = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.cq = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        nn.init.zeros_(self.copt[2].weight); nn.init.zeros_(self.copt[2].bias)
        nn.init.zeros_(self.cq[2].weight); nn.init.zeros_(self.cq[2].bias)
        self.isolate = False
        self.span = span
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)
        # start option vectors at the same scale as token embeddings, so option
        # logits begin comparable to vocabulary logits instead of swamping them
        nn.init.normal_(self.clen.weight, std=0.02)
        nn.init.eye_(self.cproj.weight)
        nn.init.zeros_(self.cproj.bias)

    def hidden(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            h = b(h)
        return self.ln(h)

    def vocab_logits(self, h):
        return h @ self.emb.weight.T

    def option_logits(self, h, cands, lens):
        """h (..., d); cands (..., K, L); lens (..., K) -> (..., K*(L-1)) for prefixes of length 2..L."""
        L = cands.shape[-1]
        if self.isolate:  # option head reads LM features but cannot change them
            h = h.detach()
            e = F.embedding(cands, self.emb.weight.detach()) + self.cpos[:L]
        else:
            e = self.emb(cands) + self.cpos[:L]
        n = torch.arange(1, L + 1, device=h.device, dtype=e.dtype)
        pref = (e.cumsum(-2) / n[:, None])[..., 1:, :]                     # (..., K, L-1, d)
        lengths = torch.arange(2, L + 1, device=h.device)
        opt = self.cproj(pref + self.clen(lengths))
        opt = opt + self.copt(opt)
        q = h + self.cq(h)
        s = (opt * q[..., None, None, :]).sum(-1)                           # (..., K, L-1)
        valid = lengths <= lens[..., None]
        return s.masked_fill(~valid, float("-inf")).flatten(-2)

    def unified_logits(self, h, cands, lens, detach_vocab=False):
        v = self.vocab_logits(h)
        if detach_vocab:
            v = v.detach()
        return torch.cat([v, self.option_logits(h, cands, lens)], dim=-1)


# ----------------------------------------------------------------- losses

def targets(chunk, q, cands, V):
    """Positive mask over the unified menu at positions q.
    chunk (B, T+1); q (B, P) index of the first token to predict; cands (B, P, K, L)."""
    B, P, K, L = cands.shape
    Tp1 = chunk.shape[1]
    idx = q[..., None] + torch.arange(L, device=q.device)                  # (B, P, L)
    inside = idx < Tp1
    truth = chunk.gather(1, idx.clamp(max=Tp1 - 1).view(B, -1)).view(B, P, L)
    truth = truth.masked_fill(~inside, -1)
    match = (cands == truth[:, :, None, :]) & (cands != 0)
    lcp = match.long().cumprod(-1).sum(-1)                                  # (B, P, K)
    best = lcp.max(-1).values                                               # (B, P)
    use_opt = best >= 2
    pos_opt = (lcp == best[..., None]) & use_opt[..., None]                 # (B, P, K)
    which = F.one_hot((best - 2).clamp(min=0), L - 1).bool()                # (B, P, L-1)
    pos_opt = (pos_opt[..., None] & which[:, :, None, :]).flatten(-2)       # (B, P, K*(L-1))
    pos_voc = F.one_hot(truth[..., 0].clamp(min=0), V).bool() & ~use_opt[..., None]
    return torch.cat([pos_voc, pos_opt], dim=-1), best


def unified_loss(logits, pos):
    logits = logits.float()
    return (torch.logsumexp(logits, -1) - torch.logsumexp(logits.masked_fill(~pos, float("-inf")), -1)).mean()


# ----------------------------------------------------------------- eval

@torch.no_grad()
def val_loss(model, vchunks, device, batch=64, max_batches=50):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, min(len(vchunks), batch * max_batches), batch):
        c = vchunks[i:i + batch].to(device)
        with autocast(device):
            lg = model.vocab_logits(model.hidden(c[:, :-1]))
        tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), c[:, 1:].reshape(-1), reduction="sum").item()
        n += c[:, 1:].numel()
    model.train()
    return tot / n


def split_docs(stream):
    docs, cur = [], []
    for t in stream.tolist():
        if t == EOS:
            if cur:
                docs.append(cur)
            cur = []
        else:
            cur.append(t)
    return docs


def step_scores(model, doc, menu, args, device):
    x = torch.tensor(doc[-args.seq:], device=device)[None]
    with autocast(device):
        h = model.hidden(x)[0, -1]
    if args.mode == "lm" or not menu:
        return model.vocab_logits(h).float(), None
    arr, lens = menu_array(menu, args.k, args.span)
    c, l = torch.tensor(arr, device=device), torch.tensor(lens, device=device)
    return model.unified_logits(h.float(), c, l).float(), arr


def decide(logits, arr, V, L, tau, top_vocab=64):
    """Accept the longest prefix whose total probability (summed over every option that
    starts with it) is at least tau; otherwise the most likely single token.
    Duplicated prefixes across candidates pool their probability instead of competing."""
    p = F.softmax(logits, -1)
    marg = {}
    tv = torch.topk(p[:V], min(top_vocab, V))
    for prob, t in zip(tv.values.tolist(), tv.indices.tolist()):
        marg[(t,)] = marg.get((t,), 0.0) + prob
    if arr is not None:
        po = p[V:].tolist()
        for j, prob in enumerate(po):
            if prob <= 0:
                continue
            k, l = divmod(j, L - 1)
            toks = tuple(int(t) for t in arr[k, :l + 2])
            for i in range(1, len(toks) + 1):
                marg[toks[:i]] = marg.get(toks[:i], 0.0) + prob
    ok = [s for s, m in marg.items() if m >= tau]
    if ok:
        best = max(ok, key=lambda s: (len(s), marg[s]))
    else:
        best = max((s for s in marg if len(s) == 1), key=lambda s: marg[s])
    return list(best)


def option_tokens(choice, V, arr, L):
    if choice < V:
        return [choice]
    j = choice - V
    k, l = divmod(j, L - 1)
    return [int(t) for t in arr[k, :l + 2]]


@torch.no_grad()
def walk(model, store, docs, args, device, V, tau):
    """Teacher-forced: the model picks; correct picks advance by their length, wrong ones by 1."""
    model.eval()
    steps = correct = tokens = oracle_tokens = 0
    c_tokens = c_errors = 0  # prefix-credit accounting, run alongside on the same picks
    tok_limit = args.walk_tokens
    for doc in docs:
        pos = 1
        while pos < len(doc) and tokens < tok_limit:
            menu = build_menu(store, doc[:pos], args.k, args.span, args.context) if args.mode == "menu" else []
            logits, arr = step_scores(model, doc[:pos], menu, args, device)
            pick = decide(logits, arr, V, args.span, tau)
            truth = doc[pos:pos + args.span]
            ok = pick == truth[:len(pick)]
            best = max([1] + [len(_lcp(m, truth)) for m in menu])
            oracle_tokens += best
            steps += 1
            good = len(_lcp(pick, truth))
            c_tokens += good if good == len(pick) else good + 1
            c_errors += good != len(pick)
            if ok:
                correct += 1
                tokens += len(pick)
                pos += len(pick)
            else:
                tokens += 1
                pos += 1
        if tokens >= tok_limit:
            break
    model.train()
    return {
        "walk_steps": steps,
        "walk_tokens": tokens,
        "step_accuracy": correct / steps,
        "tokens_per_step": tokens / steps,
        "errors_per_1k_tokens": 1000 * (steps - correct) / tokens,
        "oracle_tokens_per_step_same_menus": oracle_tokens / steps,
        "credit_tokens_per_pick": c_tokens / steps,
        "credit_errors_per_1k_tokens": 1000 * c_errors / c_tokens,
    }


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


@torch.no_grad()
def generate(model, store, prompts, vocab, args, device):
    model.eval()
    V = len(vocab)
    samples, steps, toks = [], 0, 0
    for p in prompts:
        doc = list(p)
        while len(doc) < len(p) + args.gen_len:
            menu = build_menu(store, doc, args.k, args.span, args.context) if args.mode == "menu" else []
            logits, arr = step_scores(model, doc, menu, args, device)
            logits = logits / args.temp
            top = torch.topk(logits, min(args.topk, logits.numel()))
            choice = int(top.indices[torch.multinomial(F.softmax(top.values, -1), 1)])
            new = option_tokens(choice, V, arr, args.span)
            steps += 1
            if EOS in new:
                new = new[:new.index(EOS)]
                doc += new
                toks += len(new) + 1
                break
            doc += new
            toks += len(new)
        samples.append(doc)
    model.train()
    texts = [vocab.decode(s) for s in samples]
    grams = [tuple(s[i:i + 2]) for s in samples for i in range(len(s) - 1)]
    rep4 = np.mean([1 - len(set(tuple(s[i:i + 4]) for i in range(len(s) - 3))) / max(1, len(s) - 3)
                    for s in samples])
    return texts, {"gen_tokens_per_step": toks / steps, "gen_distinct2": len(set(grams)) / max(1, len(grams)),
                   "gen_repeated_4gram_share": float(rep4),
                   "gen_avg_len": float(np.mean([len(s) for s in samples]))}


def judge_ppl(texts, name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    nll, n = 0.0, 0
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt").input_ids[:, :512].to(device)
            if ids.shape[1] < 2:
                continue
            out = m(ids, labels=ids)
            nll += out.loss.item() * (ids.shape[1] - 1)
            n += ids.shape[1] - 1
    return math.exp(nll / n)


# ----------------------------------------------------------------- main

def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--mode", choices=["lm", "menu"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the unified-menu loss")
    ap.add_argument("--isolate", action="store_true",
                    help="option head can't change any LM weight (implies --detach-vocab): the LM trains"
                         " exactly as in lm mode and the head learns on top of its features")
    ap.add_argument("--detach-vocab", action="store_true",
                    help="menu loss can't push vocabulary logits around (no conflict with the LM loss);"
                         " options learn to compete against the LM's own distribution")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--walk-tokens", type=int, default=20000)
    ap.add_argument("--accept", default="0.5",
                    help="walk: accept the longest prefix with at least this total probability;"
                         " comma list runs one walk per value, e.g. 0.3,0.5,0.7")
    ap.add_argument("--gen", type=int, default=50, help="number of generated samples")
    ap.add_argument("--gen-len", type=int, default=200)
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--topk", type=int, default=40)
    ap.add_argument("--judge", default="", help="HF model for judge perplexity, e.g. roneneldan/TinyStories-33M")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="load runs/<name>/model.pt and only evaluate")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text())
    args.seq, args.k, args.span, args.context = meta["seq"], meta["k"], meta["span"], meta["context"]
    vocab = Vocab.load(data_dir / "vocab.json")
    V = len(vocab)
    z = np.load(data_dir / "data.npz")
    chunks = torch.from_numpy(z["chunks"].astype(np.int64))
    mpos = torch.from_numpy(z["mpos"].astype(np.int64))
    mcand = torch.from_numpy(z["mcand"].astype(np.int64))
    mlen = torch.from_numpy(z["mlen"].astype(np.int64))
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))

    if args.isolate:
        args.detach_vocab = True
    model = Decider(V, args.d, args.layers, args.heads, args.seq, args.span).to(device)
    model.isolate = args.isolate
    n_params = sum(p.numel() for p in model.parameters())
    n_cand = sum(p.numel() for n, p in model.named_parameters() if n.startswith("c"))
    print(f"params {n_params / 1e6:.2f}M (candidate encoder {n_cand / 1e3:.0f}k, unused in lm mode)"
          f"   vocab {V}   train chunks {len(chunks):,}   device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup)
                                              * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    run = Path("runs") / args.name
    run.mkdir(parents=True, exist_ok=True)
    history = []
    t0 = time.time()
    if args.eval_only:
        model.load_state_dict(torch.load(run / "model.pt", map_location=device)["model"])
        history.append({"step": 0, "val_lm_loss": val_loss(model, vchunks, device)})
    for step in range(0 if args.eval_only else args.steps):
        i = torch.randint(0, len(chunks), (args.batch,))
        c = chunks[i].to(device)
        with autocast(device):
            h = model.hidden(c[:, :-1])
            lm = F.cross_entropy(model.vocab_logits(h).float().reshape(-1, V), c[:, 1:].reshape(-1))
            loss, um, share = lm, torch.tensor(0.0), 0.0
            if args.mode == "menu":
                q, cd, ln = mpos[i].to(device), mcand[i].to(device), mlen[i].to(device)
                hs = h.gather(1, (q - 1)[..., None].expand(-1, -1, h.shape[-1])).float()
                pos, best = targets(c, q, cd, V)
                um = unified_loss(model.unified_logits(hs, cd, ln, args.detach_vocab), pos)
                loss = lm + args.lam * um
                share = (best >= 2).float().mean().item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step:>6}  lm {lm.item():.3f}  menu {um.item():.3f}  copy-target share {share:.2f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            vl = val_loss(model, vchunks, device)
            history.append({"step": step + 1, "val_lm_loss": vl})
            print(f"  val lm loss {vl:.4f}  ppl {math.exp(vl):.2f}", flush=True)
    if not args.eval_only:
        torch.save({"model": model.state_dict(), "args": vars(args)}, run / "model.pt")

    print("evaluating ...")
    S = build_store(z["store_ids"].astype(np.int64), args.context, args.span)
    docs = split_docs(z["val_stream"])
    res = {"mode": args.mode, "params": n_params, "train_seconds": time.time() - t0,
           "val_lm_loss": history[-1]["val_lm_loss"], "val_ppl": math.exp(history[-1]["val_lm_loss"]),
           "history": history}
    taus = [float(t) for t in args.accept.split(",")]
    for tau in taus:
        w = walk(model, S, docs, args, device, V, tau)
        if tau == taus[0]:
            res.update(w)
        res.setdefault("walk_by_accept", {})[str(tau)] = w
    prompts = [d[:args.prompt_len] for d in docs[-args.gen:] if len(d) > args.prompt_len]
    texts, gstats = generate(model, S, prompts, vocab, args, device)
    res.update(gstats)
    if args.judge:
        res["judge"] = args.judge
        res["judge_ppl"] = judge_ppl(texts, args.judge, device)
    (run / "samples.txt").write_text("\n\n---\n\n".join(texts))
    (run / ("results_eval.json" if args.eval_only else "results.json")).write_text(json.dumps(res, indent=2))
    if len(taus) > 1:
        print(f"{'accept':>8} {'tok/step':>9} {'err/1k':>8} {'step acc':>9}   {'credit tok/pick':>15} {'credit err/1k':>13}")
        for t, w in res["walk_by_accept"].items():
            print(f"{t:>8} {w['tokens_per_step']:>9.3f} {w['errors_per_1k_tokens']:>8.1f} {w['step_accuracy']:>9.3f}"
                  f"   {w['credit_tokens_per_pick']:>15.3f} {w['credit_errors_per_1k_tokens']:>13.1f}")
    for k, v in res.items():
        if k not in ("history", "walk_by_accept"):
            print(f"{k:>34}: {v:.4f}" if isinstance(v, float) else f"{k:>34}: {v}")


if __name__ == "__main__":
    main()
