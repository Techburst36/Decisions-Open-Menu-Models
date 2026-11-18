#!/usr/bin/env python3
"""
menu_oracle.py - how good could a "decision model + retrieval menu" be?

Measures the CEILING of the idea before any decider is trained.

Setup being simulated
  store     : a training corpus, indexed with a suffix array
  proposer  : finds the longest suffix of the current text that occurs in the
              store, and offers the K most common continuations (each up to L
              tokens long), backing off to shorter contexts to fill the menu
  decider   : an ORACLE. It picks the candidate sharing the longest prefix with
              the true continuation and accepts exactly that many tokens.
              One decision = (which candidate, where to cut).
  miss      : no candidate gets even the first token right. One token is then
              emitted by a fallback that costs --miss-cost extra decisions.

A real decider can only do worse than the oracle, so:
  tok/dec       counts every step as one decision (optimistic)
  tok/dec+miss  also charges --miss-cost extra decisions per miss (realistic)
  An LLM is 1.00 on both. Below 1 on tok/dec+miss means no gain on this corpus;
  2 or more means it is worth training a decider.

CPU only. Needs numpy. Optional: tiktoken (for --bpe).

Examples
  python menu_oracle.py --train stories.txt
  python menu_oracle.py --train src/ --ext .py --k 1,4,8,16 --span 8
  python menu_oracle.py --train train.txt --eval heldout.txt --json out.json
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter

import numpy as np

# newline+indent is its own token; spaces before a word attach to it (keeps the vocab small on code)
BOUNDARY = 2**32 - 1  # document separator: never matched, never offered
BOUNDARY_B = BOUNDARY.to_bytes(4, "big")
TOKEN_RE = re.compile(r"\n[ \t]*|[ \t]*(?:\w+|[^\w\s])|[ \t]+")


# ---------------------------------------------------------------- loading

def read_paths(paths, exts, exclude=()):
    texts = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in sorted(os.walk(p)):
                for f in sorted(files):
                    if exts and not f.endswith(tuple(exts)):
                        continue
                    if any(x in os.path.join(root, f) for x in exclude):
                        continue
                    try:
                        with open(os.path.join(root, f), encoding="utf-8") as fh:
                            texts.append(fh.read())
                    except (UnicodeDecodeError, OSError):
                        pass
        else:
            with open(p, encoding="utf-8", errors="ignore") as fh:
                texts.append(fh.read())
    return texts


def tokenize(texts, bpe):
    """Returns a list of token-id lists, one per document."""
    if bpe:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return [enc.encode(t, disallowed_special=()) for t in texts], None
    vocab = {}
    docs = []
    for t in texts:
        docs.append([vocab.setdefault(tok, len(vocab)) for tok in TOKEN_RE.findall(t)])
    return docs, vocab


# ---------------------------------------------------------------- index

def build_suffix_array(ids, depth):
    """Suffix array sorted on the first `depth` tokens (prefix doubling)."""
    n = len(ids)
    rank = ids.astype(np.int64)
    k = 1
    while True:
        r2 = np.full(n, -1, dtype=np.int64)
        r2[: n - k] = rank[k:]
        order = np.lexsort((r2, rank))
        ro, r2o = rank[order], r2[order]
        change = np.zeros(n, dtype=np.int64)
        change[1:] = (ro[1:] != ro[:-1]) | (r2o[1:] != r2o[:-1])
        new_sorted = np.cumsum(change)
        rank = np.empty(n, dtype=np.int64)
        rank[order] = new_sorted
        k *= 2
        if new_sorted[-1] == n - 1 or k >= depth:
            return order


class Store:
    """Token ids kept as big-endian uint32 bytes so slices compare lexicographically."""

    def __init__(self, ids, depth):
        self.n = len(ids)
        self.buf = np.asarray(ids, dtype=">u4").tobytes()
        self.sa = build_suffix_array(np.asarray(ids), depth).tolist()
        top = Counter(t for t in ids.tolist() if t != BOUNDARY).most_common(64)
        self.unigrams = [int(t).to_bytes(4, "big") for t, _ in top]

    def find_range(self, pat):
        """[lo, hi) of suffixes that start with the byte pattern `pat`."""
        buf, sa, w = self.buf, self.sa, len(pat)
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            s = sa[mid] * 4
            if buf[s:s + w] < pat:
                lo = mid + 1
            else:
                hi = mid
        start = lo
        hi = self.n
        while lo < hi:
            mid = (lo + hi) // 2
            s = sa[mid] * 4
            if buf[s:s + w] <= pat:
                lo = mid + 1
            else:
                hi = mid
        return start, lo

    def longest_match(self, ctx):
        """Largest m such that the last m tokens of ctx occur in the store."""
        lo, hi = 0, len(ctx) // 4
        best = (0, 0, self.n)
        while lo < hi:
            m = (lo + hi + 1) // 2
            a, b = self.find_range(ctx[len(ctx) - 4 * m:])
            if b > a:
                lo, best = m, (m, a, b)
            else:
                hi = m - 1
        return best

    def menu(self, ctx, k, span, samples):
        """Up to k candidate continuations (bytes), best first."""
        m, a, b = self.longest_match(ctx)
        m_static = m
        # Stride sampling over the sorted range is stratified, not biased: suffixes
        # sharing the matched context are sorted by what follows, so each
        # continuation forms a contiguous block and gets samples in proportion
        # to its size (to within one). Ranges smaller than `samples` are exact.
        out, seen = [], set()
        buf, sa = self.buf, self.sa
        while m > 0 and len(out) < k:
            count = b - a
            step = max(1, count // samples)
            c = Counter()
            for j in range(a, b, step):
                s = (sa[j] + m) * 4
                cont = cut_at_boundary(buf[s:s + 4 * span])
                if cont:
                    c[cont] += 1
            for cont, _ in c.most_common(k):
                if cont not in seen:
                    seen.add(cont)
                    out.append(cont)
                    if len(out) == k:
                        break
            m = m // 2 if m > 1 else 0
            if m:
                a, b = self.find_range(ctx[len(ctx) - 4 * m:])
        return out, m_static

    def pad(self, out, k):
        """Fill remaining slots with globally frequent single tokens."""
        seen = set(out)
        for u in self.unigrams:
            if len(out) >= k:
                break
            if u not in seen:
                seen.add(u)
                out.append(u)
        return out


def cut_at_boundary(b):
    for i in range(0, len(b), 4):
        if b[i:i + 4] == BOUNDARY_B:
            return b[:i]
    return b


def lcp_tokens(a, b):
    n = min(len(a), len(b)) // 4
    i = 0
    while i < n and a[4 * i:4 * i + 4] == b[4 * i:4 * i + 4]:
        i += 1
    return i


# ---------------------------------------------------------------- walk

class SelfIndex:
    """Suffix lookup over the current document's already-produced tokens (prompt + output so far)."""
    ORDERS = (16, 8, 4, 2, 1)

    def __init__(self, ev, start):
        self.ev, self.start, self.upto = ev, start, start
        self.maps = {m: {} for m in self.ORDERS}

    def advance(self, pos):
        ev = self.ev
        for q in range(self.upto, pos):
            for m in self.ORDERS:
                if q + 1 - m >= self.start:
                    key = ev[4 * (q + 1 - m):4 * (q + 1)]
                    self.maps[m].setdefault(key, []).append(q + 1)
        self.upto = max(self.upto, pos)

    def menu(self, ctx, pos, k, span):
        ev = self.ev
        for m in self.ORDERS:
            if len(ctx) < 4 * m:
                continue
            found = self.maps[m].get(ctx[len(ctx) - 4 * m:])
            if not found:
                continue
            out, seen = [], set()
            for p in reversed(found):  # most recent first
                cont = cut_at_boundary(ev[4 * p:4 * min(p + span, pos)])
                if cont and cont not in seen:
                    seen.add(cont)
                    out.append(cont)
                    if len(out) == k:
                        break
            if out:
                return out, m
        return [], 0


def walk(store, ev, k, span, ctx_len, samples, use_self, cuts):
    n = len(ev) // 4
    pos = hits = misses = 0
    pad_hits = self_hits = rank1 = 0
    spans = Counter()
    doc_start = 0
    menu_time = 0.0
    selfidx = SelfIndex(ev, 0)
    while pos < n:
        if ev[4 * pos:4 * pos + 4] == BOUNDARY_B:
            pos += 1
            doc_start = pos
            selfidx = SelfIndex(ev, pos)
            continue
        ctx = ev[4 * max(doc_start, pos - ctx_len):4 * pos]
        truth = cut_at_boundary(ev[4 * pos:4 * (pos + span)])
        t = time.perf_counter()
        st, ms = store.menu(ctx, k, span, samples)
        dy, md = [], 0
        if use_self:
            selfidx.advance(pos)
            dy, md = selfidx.menu(ctx, pos, k, span)
        dyset = set(dy)
        first, second = (dy, st) if md and md >= ms else (st, dy)
        cands, seen = [], set()
        for c in first + second:
            if c not in seen:
                seen.add(c)
                cands.append(c)
        cands = cands[:k]
        n_real = len(cands)
        cands = store.pad(cands, k)
        menu_time += time.perf_counter() - t
        best, best_rank = 0, -1
        for r, cand in enumerate(cands):
            l = lcp_tokens(cand, truth)
            if cuts:
                l = max((c for c in cuts if c <= l), default=0)
            if l > best:
                best, best_rank = l, r
        if best:
            hits += 1
            spans[best] += 1
            rank1 += best_rank == 0
            if best_rank >= n_real:
                pad_hits += 1
            elif cands[best_rank] in dyset:
                self_hits += 1
            pos += best
        else:
            misses += 1
            pos += 1
    real = n - sum(1 for i in range(0, len(ev), 4) if ev[i:i + 4] == BOUNDARY_B)
    return real, hits, misses, spans, rank1, menu_time, pad_hits, self_hits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="files or folders for the store")
    ap.add_argument("--eval", nargs="+", help="held-out files/folders (default: split off the end of train)")
    ap.add_argument("--ext", nargs="*", default=[], help="only read files with these extensions, e.g. .py .txt")
    ap.add_argument("--doc-sep", default="", help="split files into documents on this string, e.g. '<|endoftext|>'")
    ap.add_argument("--exclude", nargs="*", default=[], help="skip files whose path contains any of these strings")
    ap.add_argument("--holdout-frac", type=float, default=0.02, help="share of documents held out when --eval is absent")
    ap.add_argument("--k", default="1,4,8,16", help="menu sizes to test")
    ap.add_argument("--span", type=int, default=8, help="max tokens per candidate (L)")
    ap.add_argument("--context", type=int, default=16, help="max context tokens used for matching")
    ap.add_argument("--samples", type=int, default=128, help="occurrences sampled per context level")
    ap.add_argument("--max-train-tokens", type=int, default=5_000_000)
    ap.add_argument("--eval-tokens", type=int, default=10_000)
    ap.add_argument("--miss-cost", type=float, default=4.0, help="extra decisions the token fallback costs on a miss")
    ap.add_argument("--no-self", action="store_true",
                    help="disable the in-document index (prompt + output so far); static store only")
    ap.add_argument("--cuts", default="", help="allowed cut lengths, e.g. 1,2,4,8 (default: any length)")
    ap.add_argument("--miss-sweep", default="1,2,4,8,16", help="miss costs for the sensitivity table")
    ap.add_argument("--bpe", action="store_true", help="use GPT-2 BPE via tiktoken instead of the regex tokenizer")
    ap.add_argument("--json", help="write results to this file")
    args = ap.parse_args()

    t0 = time.time()
    train_texts = read_paths(args.train, args.ext, args.exclude)
    if args.doc_sep:
        train_texts = [d for t in train_texts for d in t.split(args.doc_sep) if d.strip()]
    if not train_texts:
        sys.exit("no training text found")
    if args.eval:
        eval_texts = read_paths(args.eval, args.ext, args.exclude)
    elif len(train_texts) > 1:
        cut = max(1, int(len(train_texts) * args.holdout_frac))
        train_texts, eval_texts = train_texts[:-cut], train_texts[-cut:]
    else:
        t = train_texts[0]
        cut = int(len(t) * (1 - args.holdout_frac))
        cut = t.rfind("\n", 0, cut) + 1 or cut
        train_texts, eval_texts = [t[:cut]], [t[cut:]]

    docs, vocab = tokenize(train_texts + eval_texts, args.bpe)
    def join(ds, limit):
        out = []
        for d in ds:
            if not d:
                continue
            out.extend(d)
            out.append(BOUNDARY)
            if len(out) >= limit:
                break
        return out[:limit]

    tr = join(docs[:len(train_texts)], args.max_train_tokens)
    ev = join(docs[len(train_texts):], args.eval_tokens)
    if not tr or not ev:
        sys.exit("empty train or eval set after tokenizing")
    tr = np.asarray(tr, dtype=np.int64)
    ev_buf = np.asarray(ev, dtype=">u4").tobytes()
    real_ev = [t for t in ev if t != BOUNDARY]
    vsize = (max(int(tr[tr != BOUNDARY].max()), max(real_ev)) + 1) if args.bpe else len(vocab)
    unseen = len(set(real_ev) - set(tr.tolist()))

    print(f"store: {int((tr != BOUNDARY).sum()):,} tokens   eval: {len(real_ev):,} tokens   vocab: {vsize:,}"
          f"   eval token types never seen in store: {unseen}")
    store = Store(tr, depth=args.context + args.span)
    print(f"index built in {time.time() - t0:.1f}s\n")

    cuts = sorted(int(x) for x in args.cuts.split(",")) if args.cuts else None
    print(f"in-document index: {'off' if args.no_self else 'on'}   cuts: {args.cuts or 'any'}")
    results = []
    hdr = (f"{'K':>3} {'bits/dec':>8} {'hit%':>6} {'avg span':>8} {'rank1%':>7} {'tok/dec':>8}"
           f" {'tok/dec+miss':>12} {'pad%':>5} {'self%':>5} {'menu us':>8}")
    print(hdr)
    print("-" * len(hdr))
    for k in [int(x) for x in args.k.split(",")]:
        n, hits, misses, spans, rank1, mtime, pad_hits, self_hits = walk(
            store, ev_buf, k, args.span, args.context, args.samples, not args.no_self, cuts)
        steps = hits + misses
        covered = sum(l * c for l, c in spans.items())
        r = {
            "k": k,
            "bits_per_decision": math.log2(k * args.span + 1),
            "hit_rate": hits / steps,
            "avg_span_on_hit": covered / hits if hits else 0.0,
            "rank1_share_of_hits": rank1 / hits if hits else 0.0,
            "tokens_per_decision": n / steps,
            "tokens_per_decision_with_miss_cost": n / (steps + misses * args.miss_cost),
            "span_hist": {str(l): spans[l] for l in sorted(spans)},
            "menu_us_per_decision": 1e6 * mtime / steps,
            "pad_share_of_hits": pad_hits / hits if hits else 0.0,
            "self_share_of_hits": self_hits / hits if hits else 0.0,
            "miss_sweep": {str(c): n / (steps + misses * c)
                           for c in [float(x) for x in args.miss_sweep.split(",")]},
        }
        results.append(r)
        print(f"{k:>3} {r['bits_per_decision']:>8.1f} {100 * r['hit_rate']:>6.1f} {r['avg_span_on_hit']:>8.2f}"
              f" {100 * r['rank1_share_of_hits']:>7.1f} {r['tokens_per_decision']:>8.2f}"
              f" {r['tokens_per_decision_with_miss_cost']:>12.2f} {100 * r['pad_share_of_hits']:>5.1f}"
              f" {100 * r['self_share_of_hits']:>5.1f} {r['menu_us_per_decision']:>8.0f}")

    costs = args.miss_sweep.split(",")
    print("\nmiss-cost sensitivity (tok/dec+miss):")
    print("  K " + "".join(f"{'c=' + c:>8}" for c in costs))
    for r in results:
        print(f"{r['k']:>3} " + "".join(f"{v:>8.2f}" for v in r["miss_sweep"].values()))

    best = max(results, key=lambda r: r["tokens_per_decision"])
    v = best["tokens_per_decision"]
    verdict = ("no gain over one token per decision" if v < 1.2 else "marginal" if v < 2
               else "worth training a decider")
    print(f"\nbest (unified menu, miss cost 0): K={best['k']} at {v:.2f} tokens/decision -> {verdict}")
    print("reference: an LLM is 1.00 token/decision at ~%.1f bits/decision" % math.log2(max(vsize, 2)))
    print("pad% = hits that came from the global frequent-token filler, not a context match")
    print("self% = hits that came from earlier in the same document")
    print("miss cost 1 = fallback is one pass of an LM head on the same core (the FPGA case)")
    print("menu us = time to build one menu in this Python prototype (an upper bound; a C/FPGA index is far faster)")
    print("columns: hit% = menu had the right next token; rank1% = hits where the top candidate was best"
          "\n         (high rank1% means the proposer alone does the work and the decider only picks the cut)")
    print(f"total time {time.time() - t0:.1f}s")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"args": vars(args), "store_tokens": len(tr), "eval_tokens": len(ev),
                       "vocab": vsize, "results": results}, fh, indent=2)


if __name__ == "__main__":
    main()
