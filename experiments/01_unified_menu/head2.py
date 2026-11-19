#!/usr/bin/env python3
"""Head v2 for the code setup: menus with provenance, a no-learning baseline, and a head
that can be trained on your own repo.

Why: the truth-trained head (distill.py --target truth) was trained on library positions,
where store candidates come from other libraries, and tested on your code, where the best
candidates come from your own repo. It had no way to tell the two apart.

Every candidate now carries four signals:
  m       how many context tokens matched in the store (longer = more specific)
  source  0 = earlier in the same file, 1 = your repo, 2 = library code
  share   fraction of the store's occurrences that continue this way
  count   how many occurrences the store found (log bucket)

Three things are measured on the held-out files of your repo (same walk as distill.py):
  baseline   no learning: emit the top candidate whole if its match length m >= m0
  head       learned P(candidate prefix matches the real code), emits the longest prefix it
             trusts at tau, else the LM's own token
Training data for the head (--train-on):
  own        positions in your repo's store files, each file removed from the store while its
             own positions are labelled (leave-one-file-out), so nothing leaks
  lib        library training chunks (what distill.py did)
  both       both

  python head2.py --run runs/code_lm                      # head on own + lib, with signals
  python head2.py --run runs/code_lm --train-on lib       # isolate the effect of training data
  python head2.py --run runs/code_lm --no-features        # isolate the effect of the signals
  python head2.py --run runs/code_lm --baseline-only
"""
import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from menus import BOUNDARY, EOS, Vocab, build_store, self_candidates
from menu_oracle import cut_at_boundary
from prep import list_files, read_file, split_own
from train import Decider, autocast, split_docs


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------- menus with provenance

def store_cands(store, ctx_b, k, span, samples, excl=None):
    """Longest context match with at least one usable occurrence (outside `excl`)."""
    if not ctx_b:
        return []
    m, a, b = store.longest_match(ctx_b)
    buf, sa = store.buf, store.sa
    while m > 0:
        step = max(1, (b - a) // samples)
        c = Counter()
        for j in range(a, b, step):
            p = sa[j]
            if excl and excl[0] <= p < excl[1]:
                continue
            cont = cut_at_boundary(buf[(p + m) * 4:(p + m + span) * 4])
            if len(cont) >= 8:
                c[cont] += 1
        if c:
            tot = sum(c.values())
            return [(tuple(int(t) for t in np.frombuffer(cb, dtype=">u4")), m, n / tot, tot)
                    for cb, n in c.most_common(k)]
        m -= 1
        if m:
            a, b = store.find_range(ctx_b[len(ctx_b) - 4 * m:])
    return []


def menu_with_features(doc, lib, own, K, L, C, samples=64, excl=None):
    """doc: tokens of the current file so far. Returns list of (tokens, m, source, share, count)."""
    ctx_b = np.asarray(doc[-C:], dtype=">u4").tobytes() if len(doc) else b""
    cands = {}

    def add(toks, m, src, share, tot):
        old = cands.get(toks)
        if old is None or (m, -src) > (old[0], -old[1]):
            cands[toks] = (m, src, share, tot)

    dy, md = self_candidates(doc, K, L)
    for t in dy:
        add(t, md, 0, 1.0 / len(dy), len(dy))
    for t, m, sh, tot in store_cands(own, ctx_b, K, L, samples, excl):
        add(t, m, 1, sh, tot)
    for t, m, sh, tot in store_cands(lib, ctx_b, K, L, samples):
        add(t, m, 2, sh, tot)
    items = sorted(cands.items(), key=lambda kv: (-kv[1][0], kv[1][1], -kv[1][2]))[:K]
    return [(t[:L],) + v for t, v in items]


def encode_menu(menu, K, L):
    arr = np.zeros((K, L), dtype=np.int64)
    lens = np.zeros(K, dtype=np.int64)
    feats = np.zeros((K, 4), dtype=np.int64)
    for i, (t, m, src, sh, tot) in enumerate(menu[:K]):
        arr[i, :len(t)] = t
        lens[i] = len(t)
        feats[i] = (min(m, 16), src, min(int(sh * 8), 7), min(int(math.log2(tot + 1)), 10))
    return arr, lens, feats


# ----------------------------------------------------------------- head

class Head(nn.Module):
    def __init__(self, d, span, use_feat):
        super().__init__()
        self.cpos = nn.Parameter(torch.zeros(span, d))
        self.clen = nn.Embedding(span + 1, d)
        self.cproj = nn.Linear(d, d)
        self.copt = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.cq = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.fm, self.fs, self.fb, self.ft = (nn.Embedding(n, d) for n in (17, 3, 8, 11))
        self.bias = nn.Linear(d, 1)
        for e in (self.clen, self.fm, self.fs, self.fb, self.ft):
            nn.init.normal_(e.weight, std=0.02)
        nn.init.eye_(self.cproj.weight)
        nn.init.zeros_(self.cproj.bias)
        for mlp in (self.copt, self.cq):
            nn.init.zeros_(mlp[2].weight)
            nn.init.zeros_(mlp[2].bias)
        self.use_feat = use_feat

    def forward(self, emb_w, h, cands, lens, feats):
        """h (B,d); cands (B,K,L); lens (B,K); feats (B,K,4) -> logits (B,K,L-1), valid mask."""
        L = cands.shape[-1]
        e = F.embedding(cands, emb_w) + self.cpos[:L]
        n = torch.arange(1, L + 1, device=h.device, dtype=e.dtype)
        pref = (e.cumsum(-2) / n[:, None])[..., 1:, :]
        lengths = torch.arange(2, L + 1, device=h.device)
        x = pref + self.clen(lengths)
        if self.use_feat:
            f = self.fm(feats[..., 0]) + self.fs(feats[..., 1]) + self.fb(feats[..., 2]) + self.ft(feats[..., 3])
            x = x + f[..., None, :]
        opt = self.cproj(x)
        opt = opt + self.copt(opt)
        q = h + self.cq(h)
        s = (opt * q[:, None, None, :]).sum(-1) + self.bias(x).squeeze(-1)
        return s, lengths <= lens[..., None]


# ----------------------------------------------------------------- data reconstruction

def reconstruct(meta, vocab, z):
    """Re-split your repo exactly as prep.py did, and check it matches the saved data."""
    rng = random.Random(meta["seed"])
    lib_files = list_files(meta["lib"], meta["ext"], meta["lib_exclude"])
    own_files = list_files(meta["own"], meta["ext"], meta["own_exclude"])
    rng.shuffle(lib_files)
    rng.shuffle(own_files)
    val_paths, store_paths = split_own(own_files, meta)
    val_named = [(p, vocab.encode(t)) for p, t in zip(val_paths, map(read_file, val_paths)) if t]
    own_val = [d for _, d in val_named]
    own_store = [vocab.encode(t) for t in map(read_file, store_paths) if t]
    vs = np.fromiter((t for d in own_val for t in (*d, EOS)), dtype=np.int64)
    if not np.array_equal(vs, z["val_stream"].astype(np.int64)):
        raise SystemExit("could not reproduce prep.py's held-out split (files changed since prep?)")
    own_ids = np.fromiter((t for d in own_store for t in (*d, BOUNDARY)), dtype=np.int64)
    sid = z["store_ids"].astype(np.int64)
    if not np.array_equal(sid[len(sid) - len(own_ids):], own_ids):
        raise SystemExit("store tail doesn't match your repo's files (files changed since prep?)")
    spans, p = [], 0
    for d in own_store:
        spans.append((p, p + len(d)))
        p += len(d) + 1
    return sid[:len(sid) - len(own_ids)], own_ids, own_store, spans, [p for p, _ in val_named]


# ----------------------------------------------------------------- training positions

@torch.no_grad()
def hidden_for_doc(model, doc, T, device):
    """h[i] = LM state after doc[:i+1], using non-overlapping windows of T tokens."""
    out = []
    for s in range(0, len(doc), T):
        x = torch.tensor(doc[s:s + T], device=device)[None]
        with autocast(device):
            out.append(model.hidden(x)[0].float().cpu())
    return torch.cat(out).numpy().astype(np.float16)


def collect(model, positions, lib, own, K, L, C, T, device):
    """positions: iterable of (doc, p, excl). Returns arrays for training."""
    H, CA, LN, FE, Y = [], [], [], [], []
    cache_doc, cache_h = None, None
    t0 = time.time()
    for n, (doc, p, excl) in enumerate(positions):
        if doc is not cache_doc:
            cache_doc, cache_h = doc, hidden_for_doc(model, doc, T, device)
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
        H.append(cache_h[p - 1])
        CA.append(arr)
        LN.append(lens)
        FE.append(feats)
        Y.append(y)
        if (n + 1) % 20000 == 0:
            log(f"  {n + 1:,} positions ({time.time() - t0:.0f}s)")
    return [np.stack(x) for x in (H, CA, LN, FE, Y)]


# ----------------------------------------------------------------- walk

@torch.no_grad()
def walk(model, head, docs, lib, own, K, L, C, T, device, walk_tokens, rule, check_fidelity=True, file_cap=0,
         unk_error=False):
    """rule(menu, probs or None) -> tokens to emit (len >= 2) or None to emit the LM's token.
    unk_error: an emitted <unk> counts as wrong even when the truth is also <unk> (strict scoring: <unk> is not
    usable code, and copying runs of <unk> would otherwise look like free tokens)."""
    steps = tokens = errors = emitted = faithful = 0
    emb_w = model.emb.weight
    per_file = []
    for i, doc in enumerate(docs):
        f0 = (steps, tokens, errors)
        end = len(doc) if not file_cap else min(len(doc), file_cap + 1)
        pos = 1
        while pos < end and (not walk_tokens or tokens < walk_tokens):
            ctx = doc[max(0, pos - T):pos]
            with autocast(device):
                hh = model.hidden(torch.tensor(ctx, device=device)[None])[0, -1].float()
            a0 = int(model.vocab_logits(hh).argmax())
            menu = menu_with_features(doc[:pos], lib, own, K, L, C)
            probs = None
            if menu and head is not None:
                arr, lens, feats = encode_menu(menu, K, L)
                lg, valid = head(emb_w, hh[None], *(torch.tensor(x, device=device)[None] for x in (arr, lens, feats)))
                probs = torch.sigmoid(lg[0]).masked_fill(~valid[0], 0).cpu().numpy()
            pick = rule(menu, probs) if menu else None
            emit = list(pick) if pick else [a0]
            if len(emit) > 1 and check_fidelity:
                seq = torch.tensor((ctx + emit)[-T:], device=device)[None]
                with autocast(device):
                    g = model.vocab_logits(model.hidden(seq)).argmax(-1)[0].tolist()
                off = seq.shape[1] - len(emit)
                agree = 0
                while agree < len(emit) and g[off - 1 + agree] == emit[agree]:
                    agree += 1
                faithful += agree
            else:
                faithful += len(emit)
            emitted += len(emit)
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
            seen = doc[:min(len(doc), end)]
            per_file.append({"i": i, "tokens": tk, "steps": st, "errors": er,
                             "unk": float(sum(t == 1 for t in seen) / max(1, len(seen)))})
        if walk_tokens and tokens >= walk_tokens:
            break
    return {"tokens_per_step": tokens / steps, "errors_per_1k_tokens": 1000 * errors / tokens,
            "fidelity_to_lm_greedy": faithful / emitted, "steps": steps, "per_file": per_file}


def coverage(doc, own, n=8, stride=4):
    """Share of the file's n-grams that occur somewhere in your repo's store (near-copy indicator)."""
    hits = tot = 0
    for p in range(0, max(0, len(doc) - n), stride):
        a, b = own.find_range(np.asarray(doc[p:p + n], dtype=">u4").tobytes())
        hits += b > a
        tot += 1
    return hits / tot if tot else 0.0


def lm_rule(menu, probs):
    return None


def baseline_rule(m0, own_only):
    def rule(menu, probs):
        t, m, src = menu[0][0], menu[0][1], menu[0][2]
        if m >= m0 and (src <= 1 or not own_only):
            return t
        return None
    return rule


def head_rule(tau):
    def rule(menu, probs):
        best, out = 1, None
        for k, (t, *_rest) in enumerate(menu):
            for l in range(len(t), 1, -1):
                if probs[k, l - 2] >= tau and l > best:
                    best, out = l, t[:l]
                    break
        return out
    return rule


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="trained LM run (model.pt)")
    ap.add_argument("--data", default="", help="data dir to evaluate on (default: the one the LM trained with)")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. cv0")
    ap.add_argument("--train-on", choices=["own", "lib", "both"], default="both")
    ap.add_argument("--no-features", action="store_true")
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--unk-is-error", action="store_true", help="strict scoring: emitting <unk> is always an error")
    ap.add_argument("--stride", type=int, default=2, help="own-repo training: label every n-th position")
    ap.add_argument("--lib-chunks", type=int, default=5000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accept", default="0.5,0.7,0.9")
    ap.add_argument("--m0", default="4,8")
    ap.add_argument("--walk-tokens", type=int, default=20000, help="0 = no overall limit")
    ap.add_argument("--file-cap", type=int, default=0, help="walk at most this many tokens per held-out file (0 = all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    run = Path(args.run)
    t0 = time.time()

    ck = torch.load(run / "model.pt", map_location=device)
    a = ck["args"]
    data = Path(args.data or a["data"])
    meta = json.loads((data / "meta.json").read_text())
    if not meta.get("lib"):
        raise SystemExit("head2.py needs a code-mode prep (prep.py --lib ... --own ...)")
    vocab = Vocab.load(data / "vocab.json")
    if len(vocab) != ck["model"]["emb.weight"].shape[0]:
        raise SystemExit("vocab size differs from the LM's: prep this data with --vocab-from <LM data>/vocab.json")
    model = Decider(len(vocab), a["d"], a["layers"], a["heads"], a["seq"], a["span"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    T, K, L, C = a["seq"], a["k"], a["span"], a["context"]

    z = np.load(data / "data.npz")
    lib_ids, own_ids, own_docs, spans, val_paths = reconstruct(meta, vocab, z)
    lib = build_store(lib_ids, C, L)
    own = build_store(own_ids, C, L)
    val_docs = split_docs(z["val_stream"])
    log(f"stores: library {len(lib_ids):,} tokens, your repo {len(own_ids):,} tokens ({len(own_docs)} files)"
        f"   held out: {len(val_docs)} files   ({time.time() - t0:.0f}s)")

    res = {"run": str(run), "data": str(data), "baseline": {}, "head": {}}
    tag = "baseline" if args.baseline_only else f"{args.train_on}{'_nofeat' if args.no_features else ''}"
    if args.tag:
        tag = f"{tag}_{args.tag}"
    res["files"] = [{"path": p, "tokens": len(d), "own_coverage": coverage(d, own)}
                    for p, d in zip(val_paths, val_docs)]
    w = walk(model, None, val_docs, lib, own, K, L, C, T, device, args.walk_tokens, lm_rule, check_fidelity=False,
             file_cap=args.file_cap, unk_error=args.unk_is_error)
    res["lm"] = w
    log(f"LM alone: {w['errors_per_1k_tokens']:.1f} err/1k")
    log("\nbaseline (no learning): emit the top candidate whole if its context match m >= m0")
    log(f"{'m0':>4} {'sources':>8} {'tok/step':>9} {'err/1k':>8} {'fidelity':>9}")
    for m0 in [int(x) for x in args.m0.split(",")]:
        for own_only in (False, True):
            w = walk(model, None, val_docs, lib, own, K, L, C, T, device, args.walk_tokens,
                     baseline_rule(m0, own_only), file_cap=args.file_cap, unk_error=args.unk_is_error)
            name = f"m{m0}_{'own' if own_only else 'all'}"
            res["baseline"][name] = w
            log(f"{m0:>4} {('own+self' if own_only else 'all'):>8} {w['tokens_per_step']:>9.3f}"
                f" {w['errors_per_1k_tokens']:>8.1f} {w['fidelity_to_lm_greedy']:>9.3f}")

    if not args.baseline_only:
        log(f"\ncollecting training positions (train-on {args.train_on}) ...")
        parts = []
        if args.train_on in ("own", "both"):
            pos = [(d, p, (s0, s1)) for d, (s0, s1) in zip(own_docs, spans) for p in range(1, len(d), args.stride)]
            parts.append(collect(model, pos, lib, own, K, L, C, T, device))
            log(f"  your repo: {len(parts[-1][0]):,} positions")
        if args.train_on in ("lib", "both"):
            chunks = z["chunks"][:args.lib_chunks].astype(np.int64)
            mpos = z["mpos"][:args.lib_chunks].astype(np.int64)
            pos = []
            for c, ch in enumerate(chunks):
                ch = ch.tolist()
                docs_by_start = {}
                for q in sorted(int(x) for x in mpos[c]):
                    start = max((i + 1 for i in range(q) if ch[i] == EOS), default=0)
                    if q - start >= 1:
                        d = docs_by_start.setdefault(start, ch[start:])  # same object -> hidden cached
                        pos.append((d, q - start, None))
            parts.append(collect(model, pos, lib, own, K, L, C, T, device))
            log(f"  library: {len(parts[-1][0]):,} positions")
        H, CA, LN, FE, Y = (np.concatenate([p[i] for p in parts]) for i in range(5))
        log(f"  {len(H):,} positions, {(Y >= 2).mean():.1%} of candidates match >= 2 tokens"
            f"   ({time.time() - t0:.0f}s)")

        head = Head(a["d"], L, not args.no_features).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
        tH, tC, tL, tF, tY = (torch.from_numpy(x) for x in (H.astype(np.float32), CA, LN, FE, Y.astype(np.int64)))
        lens = torch.arange(2, L + 1, device=device)
        for step in range(args.steps):
            i = torch.randint(0, len(tH), (args.batch,))
            h, c, ln, f, y = (x[i].to(device) for x in (tH, tC, tL, tF, tY))
            lg, valid = head(model.emb.weight, h, c, ln, f)
            target = (y[..., None] >= lens).float()
            lg = torch.where(valid, lg, torch.zeros_like(lg))
            loss = (F.binary_cross_entropy_with_logits(lg, target, reduction="none") * valid).sum() / valid.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 500 == 0:
                log(f"step {step:>5}  bce {loss.item():.4f}")
        head.eval()
        torch.save(head.state_dict(), run / f"head2_{tag}.pt")
        log(f"\nhead (train-on {args.train_on}, signals {'off' if args.no_features else 'on'})")
        log(f"{'tau':>4} {'tok/step':>9} {'err/1k':>8} {'fidelity':>9}")
        for tau in [float(x) for x in args.accept.split(",")]:
            w = walk(model, head, val_docs, lib, own, K, L, C, T, device, args.walk_tokens, head_rule(tau),
                     file_cap=args.file_cap, unk_error=args.unk_is_error)
            res["head"][str(tau)] = w
            log(f"{tau:>4} {w['tokens_per_step']:>9.3f} {w['errors_per_1k_tokens']:>8.1f}"
                f" {w['fidelity_to_lm_greedy']:>9.3f}")

    (run / f"head2_{tag}.json").write_text(json.dumps(res, indent=2))
    log(f"\nsaved {run / f'head2_{tag}.json'}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
