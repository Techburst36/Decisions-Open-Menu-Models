#!/usr/bin/env python3
"""Tiny ternary ranker on code menus (LOG queue item 5; DeepSeek: the deployed job is ranking menus).

Same setup as head2.py (code menus with provenance, lm-eval CV folds, strict <unk> scoring), but the head that
decides is a TINY ternary transformer that sees only the last C context tokens, the candidate's tokens and its four
provenance signals. It has no access to the 5M LM's hidden state. The LM is still the fallback for single tokens
(as for the zero-parameter rule), so this isolates ranking: does a ~25-100k-weight ranker beat the free rule?

The ranker reads [context | candidate] per candidate and outputs, for each prefix length l = 2..L, the logit of
"the first l tokens of this candidate match the real code". Decision as head2: emit the longest prefix it trusts
at tau, else the LM's token. Its token embeddings are a lookup table (would sit in RAM on an FPGA); the transformer
matrices are ternary (would be wired); both counts are reported.

  python ranker.py --run runs/code_lm --data data/code_lmeval_cv0 --tag lmeval_cv0 --size r32 --file-cap 1500
  RANKER=r64 NAME=lmeval bash run_ranker.sh       # all folds, then the summary
Menus for training are LM-independent, so they are cached in the data dir and reused by every ranker size.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P

from head2 import encode_menu, head_rule, log, menu_with_features, reconstruct
from menus import EOS, Vocab, build_store
from train import Decider, autocast, split_docs

RC = 16                                   # context tokens the ranker sees
SIZES = {"r32": dict(d=32, layers=2, heads=2), "r64": dict(d=64, layers=2, heads=4),
         # provenance-only controls (Gemini's ablation): no context, no candidate tokens, only the 4 signals + length
         "prov_lin": dict(d=1, mlp=False), "prov_mlp": dict(d=32, mlp=True)}


class Ternary(nn.Module):
    """absmean ternary weights {-s, 0, +s} in the forward pass, straight-through gradients (as in 02_search)."""

    def forward(self, w):
        s = w.abs().mean().clamp_min(1e-8)
        return w + ((w / s).round().clamp(-1, 1) * s - w).detach()


class Ranker(nn.Module):
    def __init__(self, vocab, d, layers, heads, C, L):
        super().__init__()
        self.C, self.L = C, L
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(C + L, d)
        self.part = nn.Embedding(2, d)
        self.fm, self.fs, self.fb, self.ft = (nn.Embedding(n, d) for n in (17, 3, 8, 11))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)
        for e in (self.emb, self.pos, self.part, self.fm, self.fs, self.fb, self.ft):
            nn.init.normal_(e.weight, std=0.02)
        for lyr in self.enc.layers:
            for mod, name in ((lyr.self_attn, "in_proj_weight"), (lyr.self_attn.out_proj, "weight"),
                              (lyr.linear1, "weight"), (lyr.linear2, "weight")):
                P.register_parametrization(mod, name, Ternary())

    def forward(self, ctx, cands, lens, feats):
        """ctx (B,C); cands (B,K,L); lens (B,K); feats (B,K,4) -> logits (B,K,L-1), valid (B,K,L-1)."""
        B, K, L = cands.shape
        c = ctx[:, None].expand(B, K, self.C)
        x = torch.cat([c, cands], -1).reshape(B * K, self.C + L)
        part = torch.cat([torch.zeros(self.C, dtype=torch.long, device=x.device),
                          torch.ones(L, dtype=torch.long, device=x.device)])
        f = (self.fm(feats[..., 0]) + self.fs(feats[..., 1]) + self.fb(feats[..., 2]) + self.ft(feats[..., 3]))
        h = self.emb(x) + self.pos.weight[None] + self.part(part)[None]
        h = h + torch.cat([torch.zeros(B * K, self.C, h.shape[-1], device=x.device),
                           f.reshape(B * K, 1, -1).expand(B * K, L, -1)], 1)
        h = self.ln(self.enc(h))
        lg = self.out(h[:, self.C + 1:]).squeeze(-1).reshape(B, K, L - 1)
        lengths = torch.arange(2, L + 1, device=x.device)
        return lg, lengths <= lens[..., None]


class Prov(nn.Module):
    """Provenance-only control: logit(first l tokens match) from match length, source, share, count and l alone.
    d=1 without MLP = logistic regression on one-hot signals; with MLP = a tiny nonlinear version."""

    def __init__(self, L, d, mlp):
        super().__init__()
        self.C, self.L = RC, L
        self.fm, self.fs, self.fb, self.ft = (nn.Embedding(n, d) for n in (17, 3, 8, 11))
        self.len = nn.Embedding(L + 1, d)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1)) if mlp else None

    def forward(self, ctx, cands, lens, feats):
        L = cands.shape[-1]
        f = self.fm(feats[..., 0]) + self.fs(feats[..., 1]) + self.fb(feats[..., 2]) + self.ft(feats[..., 3])
        lengths = torch.arange(2, L + 1, device=cands.device)
        x = f[..., None, :] + self.len(lengths)                     # (B, K, L-1, d)
        lg = self.head(x).squeeze(-1) if self.head is not None else x.sum(-1)
        return lg, lengths <= lens[..., None]


def counts(m):
    tern = nz = 0
    for mod in m.modules():
        for name, pl in getattr(mod, "parametrizations", {}).items():
            w = pl.original
            q = (w / w.abs().mean().clamp_min(1e-8)).round().clamp(-1, 1)
            tern += q.numel()
            nz += int((q != 0).sum())
    table = m.emb.weight.numel() if hasattr(m, "emb") else 0
    return tern, nz, table, sum(p.numel() for p in m.parameters())


def ctx_of(doc, p, C):
    c = doc[max(0, p - C):p]
    return [0] * (C - len(c)) + list(c)


def collect_menus(positions, lib, own, K, L, C):
    CX, CA, LN, FE, Y = [], [], [], [], []
    t0 = time.time()
    for n, (doc, p, excl) in enumerate(positions):
        menu = menu_with_features(doc[:p], lib, own, K, L, C, excl=excl)
        if not menu:
            continue
        arr, lens, feats = encode_menu(menu, K, L)
        truth = doc[p:p + L]
        y = np.zeros(K, dtype=np.int8)
        for i in range(len(menu)):
            j = 0
            while j < lens[i] and j < len(truth) and arr[i, j] == truth[j]:
                j += 1
            y[i] = j
        CX.append(ctx_of(doc, p, RC))
        CA.append(arr)
        LN.append(lens)
        FE.append(feats)
        Y.append(y)
        if (n + 1) % 50000 == 0:
            log(f"  {n + 1:,} positions ({time.time() - t0:.0f}s)")
    return [np.asarray(x) for x in (CX, CA, LN, FE, Y)]


@torch.no_grad()
def walk(model, ranker, docs, lib, own, K, L, C, T, device, rule, file_cap, unk_error):
    steps = tokens = errors = 0
    menus = recall2 = 0
    per_file = []
    for i, doc in enumerate(docs):
        f0 = (steps, tokens, errors)
        end = len(doc) if not file_cap else min(len(doc), file_cap + 1)
        pos = 1
        while pos < end:
            ctx = doc[max(0, pos - T):pos]
            with autocast(device):
                hh = model.hidden(torch.tensor(ctx, device=device)[None])[0, -1].float()
            a0 = int(model.vocab_logits(hh).argmax())
            menu = menu_with_features(doc[:pos], lib, own, K, L, C)
            truth = doc[pos:pos + L]
            pick = None
            if menu:
                menus += 1
                recall2 += any(len(t) >= 2 and list(t[:2]) == truth[:2] for t, *_ in menu)
                if ranker is not None:
                    arr, lens, feats = encode_menu(menu, K, L)
                    ten = [torch.tensor(np.asarray(x), device=device)[None]
                           for x in (ctx_of(doc, pos, ranker.C), arr, lens, feats)]
                    lg, valid = ranker(*ten)
                    probs = torch.sigmoid(lg[0].float()).masked_fill(~valid[0], 0).cpu().numpy()
                    pick = rule(menu, probs)
                else:
                    pick = rule(menu, None)
            emit = list(pick) if pick else [a0]
            truth = doc[pos:pos + len(emit)]
            ok = 0
            while ok < len(emit) and ok < len(truth) and emit[ok] == truth[ok] and not (unk_error and emit[ok] == 1):
                ok += 1
            steps += 1
            if ok == len(emit):
                tokens += ok
                pos += ok
            else:
                errors += 1
                tokens += ok + 1
                pos += ok + 1
        st, tk, er = steps - f0[0], tokens - f0[1], errors - f0[2]
        if st:
            per_file.append({"i": i, "tokens": tk, "steps": st, "errors": er})
    return {"tokens_per_step": tokens / steps, "errors_per_1k_tokens": 1000 * errors / tokens, "steps": steps,
            "menu_recall2": recall2 / max(1, menus), "per_file": per_file}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/code_lm")
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--size", choices=list(SIZES), default="r32")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--lib-chunks", type=int, default=5000)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accept", default="0.5,0.7,0.9")
    ap.add_argument("--file-cap", type=int, default=1500)
    ap.add_argument("--no-strict", action="store_true", help="count <unk> == <unk> as correct (default: strict)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    t0 = time.time()
    ck = torch.load(Path(args.run) / "model.pt", map_location=device)
    a = ck["args"]
    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text())
    vocab = Vocab.load(data / "vocab.json")
    model = Decider(len(vocab), a["d"], a["layers"], a["heads"], a["seq"], a["span"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    T, K, L, C = a["seq"], a["k"], a["span"], a["context"]
    z = np.load(data / "data.npz")
    lib_ids, own_ids, own_docs, spans, val_paths = reconstruct(meta, vocab, z)
    lib, own = build_store(lib_ids, C, L), build_store(own_ids, C, L)
    val_docs = split_docs(z["val_stream"])
    log(f"{data}: library {len(lib_ids):,} tokens, repo {len(own_ids):,} tokens, held out {len(val_docs)} files")

    cache = data / f"ranker_menus_s{args.stride}_l{args.lib_chunks}_c{RC}.npz"
    if cache.exists():
        CX, CA, LN, FE, Y = (np.load(cache)[k] for k in ("CX", "CA", "LN", "FE", "Y"))
        log(f"menus from cache: {len(CX):,} positions")
    else:
        log("collecting training menus (cached for other ranker sizes) ...")
        pos = [(d, p, (s0, s1)) for d, (s0, s1) in zip(own_docs, spans) for p in range(1, len(d), args.stride)]
        parts = [collect_menus(pos, lib, own, K, L, C)]
        chunks = z["chunks"][:args.lib_chunks].astype(np.int64)
        mpos = z["mpos"][:args.lib_chunks].astype(np.int64)
        pos = []
        for c, ch in enumerate(chunks):
            ch = ch.tolist()
            for q in sorted(int(x) for x in mpos[c]):
                start = max((i + 1 for i in range(q) if ch[i] == EOS), default=0)
                if q - start >= 1:
                    pos.append((ch[start:], q - start, None))
        parts.append(collect_menus(pos, lib, own, K, L, C))
        CX, CA, LN, FE, Y = (np.concatenate([p[i] for p in parts]) for i in range(5))
        np.savez_compressed(cache, CX=CX, CA=CA, LN=LN, FE=FE, Y=Y)
        log(f"  {len(CX):,} positions cached ({time.time() - t0:.0f}s)")

    torch.manual_seed(0)
    cfg = SIZES[args.size]
    if args.size.startswith("prov"):
        ranker = Prov(L, cfg["d"], cfg["mlp"]).to(device)
    else:
        ranker = Ranker(len(vocab), cfg["d"], cfg["layers"], cfg["heads"], RC, L).to(device)
    tern, nz, table, total = counts(ranker)
    log(f"ranker {args.size}: {tern:,} ternary weights ({nz:,} nonzero at init), {table:,} embedding-table "
        f"entries, {total:,} parameters in all")
    opt = torch.optim.AdamW(ranker.parameters(), lr=args.lr, weight_decay=0.01)
    tens = [torch.from_numpy(np.asarray(x).astype(np.int64)) for x in (CX, CA, LN, FE, Y)]
    tCX = tens[0]
    lens_all = torch.arange(2, L + 1, device=device)
    for step in range(args.steps):
        i = torch.randint(0, len(tCX), (args.batch,))
        cx, c, ln, f, y = tCX[i].to(device), *(t[i].to(device) for t in tens[1:])
        with autocast(device):
            lg, valid = ranker(cx, c, ln, f)
        lg = lg.float()
        target = (y[..., None] >= lens_all).float()
        loss = (F.binary_cross_entropy_with_logits(torch.where(valid, lg, torch.zeros_like(lg)), target,
                                                   reduction="none") * valid).sum() / valid.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == args.steps - 1:
            log(f"step {step:>5}  bce {loss.item():.4f}")
    ranker.eval()
    tern, nz, table, total = counts(ranker)
    log(f"trained: {nz:,} of {tern:,} ternary weights nonzero")

    strict = not args.no_strict
    res = {"size": args.size, "ternary_weights": tern, "nonzero": nz, "table": table, "params": total,
           "strict": strict, "ranker": {}}
    log("\n(LM-alone and rule numbers for these folds are in head2_baseline_<NAME>_strict_cv*.json)")
    log(f"{'tau':>4} {'tok/step':>9} {'err/1k':>8} {'menu recall':>12}")
    for tau in [float(x) for x in args.accept.split(",")]:
        w = walk(model, ranker, val_docs, lib, own, K, L, C, T, device, head_rule(tau), args.file_cap, strict)
        res["ranker"][str(tau)] = w
        log(f"{tau:>4} {w['tokens_per_step']:>9.3f} {w['errors_per_1k_tokens']:>8.1f} {w['menu_recall2']:>12.3f}")
    out = Path(args.run) / f"ranker_{args.size}_{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    log(f"saved {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
