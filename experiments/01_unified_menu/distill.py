#!/usr/bin/env python3
"""Distil the verifier into a cheap head.

verify.py showed the trained LM agrees with menu candidates often (~2.3 tokens per pass),
but checking costs a forward pass over every candidate. Here a cheap head learns to
*predict* what verification would accept, from the LM's features at the current position
plus a precomputed-style candidate encoding, with no pass over the candidate.

  1. label:  for training menus (from prep.py), run the frozen LM over context + candidate
             and record how many candidate tokens match its own greedy choices
  2. train:  head predicts P(LM accepts >= l tokens of candidate k), l = 2..span,
             for candidates whose first token equals the LM's own next token
  3. walk:   at each step the LM runs once (as usual). Emit the longest candidate prefix the
             head trusts at threshold tau, else the LM's own token. No candidate is verified.

Reports per tau: tokens per step, errors per 1k (vs the real text, prefix credit, comparable
with verify.py), and fidelity = share of emitted tokens that equal the LM's greedy output
(how often the head over-trusts).

  python distill.py --run runs/lm5m_v2
  python distill.py --run runs/code_lm --target truth   # learn when the STORE is right, even against the LM

--target lm    (default) labels = how many candidate tokens the LM itself agrees with; only candidates
               starting with the LM's own next token are considered. Output stays close to the LM.
--target truth labels = how many candidate tokens match the real continuation (free, no LM labelling).
               Any candidate can be emitted, even one that overrides the LM's own next token.
               This is the right target when the store knows more than the model (e.g. your own code).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from menus import Vocab, build_menu, build_store, menu_array
from train import Decider, autocast, split_docs

print_ = print


def log(*a):
    print_(*a, flush=True)


@torch.no_grad()
def label(model, chunks, mpos, mcand, mlen, T, L, device, batch_chunks=8):
    """n[c, p, k] = number of leading candidate tokens equal to the LM's greedy chain."""
    N, P, K, _ = mcand.shape
    out = np.zeros((N, P, K), dtype=np.int8)
    t0 = time.time()
    for c0 in range(0, N, batch_chunks):
        seqs, where = [], []
        for c in range(c0, min(N, c0 + batch_chunks)):
            ch = chunks[c]
            for p in range(P):
                q = int(mpos[c, p])
                ctx = ch[max(0, q - (T - L)):q].tolist()
                for k in range(K):
                    ln = int(mlen[c, p, k])
                    if ln == 0:
                        continue
                    seqs.append(ctx + mcand[c, p, k, :ln].tolist())
                    where.append((c, p, k, len(ctx), ln))
        if not seqs:
            continue
        n = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), n, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        x = x.to(device)
        with autocast(device):
            g = model.vocab_logits(model.hidden(x)).argmax(-1).cpu().numpy()
        xs = x.cpu().numpy()
        for i, (c, p, k, cl, ln) in enumerate(where):
            m = 0
            while m < ln and g[i, cl - 1 + m] == xs[i, cl + m]:
                m += 1
            out[c, p, k] = m
        if (c0 // batch_chunks) % 250 == 0:
            done = (c0 + batch_chunks) / N
            el = time.time() - t0
            log(f"  labelled {min(N, c0 + batch_chunks):,}/{N:,} chunks ({el:.0f}s, ~{el / done - el:.0f}s left)")
    return out


def head_params(model):
    return [p for n, p in model.named_parameters() if n.startswith("c")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="trained LM run directory (model.pt)")
    ap.add_argument("--label-chunks", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accept", default="0.5,0.7,0.9")
    ap.add_argument("--target", choices=["lm", "truth"], default="lm")
    ap.add_argument("--walk-tokens", type=int, default=20000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    run = Path(args.run)

    ck = torch.load(run / "model.pt", map_location=device)
    a = ck["args"]
    data = Path(a["data"])
    V = len(Vocab.load(data / "vocab.json"))
    model = Decider(V, a["d"], a["layers"], a["heads"], a["seq"], a["span"]).to(device)
    model.load_state_dict(ck["model"])
    model.isolate = True
    T, K, L, C = a["seq"], a["k"], a["span"], a["context"]
    for p in model.parameters():
        p.requires_grad_(False)
    # fresh head on top of the frozen LM
    fresh = Decider(V, a["d"], a["layers"], a["heads"], a["seq"], a["span"]).to(device)
    for (n, p), (_, q) in zip(model.named_parameters(), fresh.named_parameters()):
        if n.startswith("c"):
            p.data.copy_(q.data)
            p.requires_grad_(True)
    del fresh

    z = np.load(data / "data.npz")
    n_lab = min(args.label_chunks, len(z["chunks"]))
    chunks = z["chunks"][:n_lab].astype(np.int64)
    mpos, mcand, mlen = z["mpos"][:n_lab].astype(np.int64), z["mcand"][:n_lab].astype(np.int64), z["mlen"][:n_lab].astype(np.int64)

    lab_path = run / f"distill_labels_{n_lab}.npy"
    if args.target == "truth":
        idx = mpos[..., None] + np.arange(L)                                   # (N, P, L)
        inside = idx < chunks.shape[1]
        truth = np.take_along_axis(chunks, np.minimum(idx, chunks.shape[1] - 1).reshape(n_lab, -1), 1)
        truth = np.where(inside.reshape(n_lab, -1), truth, -1).reshape(n_lab, -1, 1, L)
        match = (mcand == truth) & (mcand != 0)
        labels = np.cumprod(match, axis=-1).sum(-1).astype(np.int8)            # (N, P, K)
        log("labels from the real text (no LM pass needed)")
    elif lab_path.exists():
        labels = np.load(lab_path)
        log(f"loaded labels {lab_path}")
    else:
        log(f"labelling {n_lab:,} chunks with the frozen LM ...")
        model.eval()
        labels = label(model, chunks, mpos, mcand, mlen, T, L, device)
        np.save(lab_path, labels)
    first_ok = labels >= 1
    what = "LM's own" if args.target == "lm" else "the real text"
    log(f"candidates whose first token = {what}: {first_ok[mlen > 0].mean():.1%};"
        f" mean matched when it is: {labels[first_ok].mean():.2f} tokens")

    # ---- train the head
    tc = torch.from_numpy(chunks)
    tq, tcd, tln = torch.from_numpy(mpos), torch.from_numpy(mcand), torch.from_numpy(mlen)
    tlab = torch.from_numpy(labels.astype(np.int64))
    opt = torch.optim.AdamW(head_params(model), lr=args.lr, weight_decay=0.01)
    lens = torch.arange(2, L + 1, device=device)
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        i = torch.randint(0, n_lab, (args.batch,))
        c, q, cd, ln, lb = (x[i].to(device) for x in (tc, tq, tcd, tln, tlab))
        with torch.no_grad(), autocast(device):
            h = model.hidden(c[:, :-1])
        hs = h.gather(1, (q - 1)[..., None].expand(-1, -1, h.shape[-1])).float()
        logit = model.option_logits(hs, cd, ln).view(*cd.shape[:3], L - 1)   # (B,P,K,L-1)
        target = (lb[..., None] >= lens).float()
        mask = lens <= ln[..., None]
        if args.target == "lm":
            mask = mask & (lb[..., None] >= 1)
        logit = torch.where(mask, logit, torch.zeros_like(logit))
        loss = (F.binary_cross_entropy_with_logits(logit, target, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0:
            with torch.no_grad():
                acc = (((logit > 0).float() == target).float() * mask).sum() / mask.sum().clamp(min=1)
            log(f"step {step:>5}  bce {loss.item():.4f}  acc {acc.item():.3f}  ({time.time() - t0:.0f}s)")
    torch.save({k: v for k, v in model.state_dict().items() if k.startswith("c")},
               run / f"distill_head_{args.target}.pt")

    # ---- walk
    model.eval()
    store = build_store(z["store_ids"].astype(np.int64), C, L)
    docs = split_docs(z["val_stream"])
    taus = [float(t) for t in args.accept.split(",")]
    res = {"run": str(run), "label_chunks": n_lab, "target": args.target, "walk": {}}
    for tau in taus:
        steps = tokens = errors = emitted = faithful = 0
        with torch.no_grad():
            for doc in docs:
                pos = 1
                while pos < len(doc) and tokens < args.walk_tokens:
                    ctx = doc[max(0, pos - T):pos]
                    x = torch.tensor(ctx, device=device)[None]
                    with autocast(device):
                        hh = model.hidden(x)[0, -1]
                    a0 = int(model.vocab_logits(hh).argmax())
                    menu = build_menu(store, doc[:pos], K, L, C)
                    if args.target == "lm":
                        menu = [m for m in menu if m[0] == a0]
                    emit = [a0]
                    if menu:
                        arr, ln = menu_array(menu, K, L)
                        cd, lt = torch.tensor(arr, device=device), torch.tensor(ln, device=device)
                        pr = torch.sigmoid(model.option_logits(hh.float(), cd, lt).view(K, L - 1)).cpu().numpy()
                        best = 1
                        for k in range(len(menu)):
                            for l in range(len(menu[k]), 1, -1):
                                if pr[k, l - 2] >= tau and l > best:
                                    best, emit = l, list(menu[k][:l])
                                    break
                    if len(emit) > 1:  # fidelity: does the LM itself agree with what the head emitted?
                        seq = torch.tensor((ctx + emit)[-T:], device=device)[None]
                        with autocast(device):
                            g = model.vocab_logits(model.hidden(seq)).argmax(-1)[0].tolist()
                        off = len(seq[0]) - len(emit)
                        agree = 0
                        while agree < len(emit) and g[off - 1 + agree] == emit[agree]:
                            agree += 1
                        faithful += agree
                    else:
                        faithful += 1
                    emitted += len(emit)
                    truth = doc[pos:pos + len(emit)]
                    ok = 0
                    while ok < len(emit) and ok < len(truth) and emit[ok] == truth[ok]:
                        ok += 1
                    steps += 1
                    if ok == len(emit):
                        tokens += ok
                        pos += ok
                    else:
                        errors += 1
                        tokens += ok + 1
                        pos += ok + 1
                if tokens >= args.walk_tokens:
                    break
        w = {"tokens_per_step": tokens / steps, "errors_per_1k_tokens": 1000 * errors / tokens,
             "fidelity_to_lm_greedy": faithful / emitted, "steps": steps}
        res["walk"][str(tau)] = w
        log(f"tau {tau}: {w['tokens_per_step']:.3f} tok/step  {w['errors_per_1k_tokens']:.1f} err/1k"
            f"  fidelity {w['fidelity_to_lm_greedy']:.3f}")
    (run / f"distill_{args.target}.json").write_text(json.dumps(res, indent=2))
    log(f"saved {run / f'distill_{args.target}.json'}")


if __name__ == "__main__":
    main()
