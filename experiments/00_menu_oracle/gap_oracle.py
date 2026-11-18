#!/usr/bin/env python3
"""
gap_oracle.py - are tokens predictable at a distance, even when the gap isn't?

Verbatim menus break at the first token that differs. A holed frame like
`( _ _ )` or `" _ _ ," said` survives variation in the middle. This script
measures how much room such frames have, before anyone builds them.

At every held-out position it matches the current context in the store
(longest suffix, as in menu_oracle.py), samples the occurrences, and for each
offset g = 1..G looks at which token sits g positions ahead in them:

  conf%    the majority token at offset g has share >= --tau (store is "sure")
  prec%    of confident predictions, how many are right
  reach%   positions where offset g is confidently AND correctly predicted
  hole%    reach% where some offset between 1 and g-1 is NOT reached:
           tokens only a holed frame could pre-commit, verbatim copying can't

If hole% stays near zero, holes add nothing over verbatim chunks. If it's a
sizeable share of reach% at g = 2..4, holed frames have room.

  python gap_oracle.py --train TinyStories.txt --doc-sep '<|endoftext|>'
  python gap_oracle.py --train ~/CORE --ext .py --exclude /venv/ /runs/ --holdout-frac 0.1
"""
import argparse
import time
from collections import Counter

import numpy as np

from menu_oracle import BOUNDARY, Store, read_paths, tokenize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--eval", nargs="+")
    ap.add_argument("--ext", nargs="*", default=[])
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--doc-sep", default="")
    ap.add_argument("--holdout-frac", type=float, default=0.02)
    ap.add_argument("--context", type=int, default=16)
    ap.add_argument("--gap", type=int, default=8, help="max offset G")
    ap.add_argument("--tau", type=float, default=0.5, help="majority share needed to count as confident")
    ap.add_argument("--min-occ", type=int, default=3, help="need at least this many occurrences to predict")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--max-train-tokens", type=int, default=5_000_000)
    ap.add_argument("--eval-tokens", type=int, default=10_000)
    ap.add_argument("--bpe", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    texts = read_paths(args.train, args.ext, args.exclude)
    if args.doc_sep:
        texts = [d for t in texts for d in t.split(args.doc_sep) if d.strip()]
    if args.eval:
        ev_texts = read_paths(args.eval, args.ext, args.exclude)
        if args.doc_sep:
            ev_texts = [d for t in ev_texts for d in t.split(args.doc_sep) if d.strip()]
    elif len(texts) > 1:
        cut = max(1, int(len(texts) * args.holdout_frac))
        texts, ev_texts = texts[:-cut], texts[-cut:]
    else:
        raise SystemExit("need several documents (use --doc-sep or --eval)")

    docs, _ = tokenize(texts + ev_texts, args.bpe)
    tr, n = [], 0
    for d in docs[:len(texts)]:
        if n >= args.max_train_tokens:
            break
        tr.extend(d)
        tr.append(BOUNDARY)
        n += len(d)
    ev_docs, m_ev = [], 0
    for d in docs[len(texts):]:
        if m_ev >= args.eval_tokens:
            break
        ev_docs.append(d[:args.eval_tokens - m_ev])
        m_ev += len(ev_docs[-1])

    store = Store(np.asarray(tr, dtype=np.int64), depth=args.context + args.gap)
    print(f"store: {n:,} tokens   eval: {m_ev:,} tokens   index built in {time.time() - t0:.1f}s\n")
    buf, sa, G = store.buf, store.sa, args.gap
    B = BOUNDARY.to_bytes(4, "big")

    conf = np.zeros(G + 1)
    right = np.zeros(G + 1)
    reach = np.zeros(G + 1)
    hole = np.zeros(G + 1)
    positions = 0
    for doc in ev_docs:
        eb = np.asarray(doc, dtype=">u4").tobytes()
        for pos in range(1, len(doc)):
            positions += 1
            ctx = eb[4 * max(0, pos - args.context):4 * pos]
            m, a, b = store.longest_match(ctx)
            # back off to the longest context that still has enough occurrences to vote
            while m > 0 and b - a < args.min_occ:
                m -= 1
                if m:
                    a, b = store.find_range(ctx[len(ctx) - 4 * m:])
            if m == 0:
                continue
            step = max(1, (b - a) // args.samples)
            cols = [Counter() for _ in range(G + 1)]
            for j in range(a, b, step):
                s = (sa[j] + m) * 4
                for g in range(1, G + 1):
                    t = buf[s + 4 * (g - 1):s + 4 * g]
                    if not t or t == B:
                        break
                    cols[g][t] += 1
            got = [False] * (G + 1)
            for g in range(1, G + 1):
                if pos + g - 1 >= len(doc) or not cols[g]:
                    break
                tok, cnt = cols[g].most_common(1)[0]
                if cnt / sum(cols[g].values()) < args.tau:
                    continue
                conf[g] += 1
                ok = tok == eb[4 * (pos + g - 1):4 * (pos + g)]
                if ok:
                    right[g] += 1
                    reach[g] += 1
                    got[g] = True
                    if not all(got[1:g]):
                        hole[g] += 1

    print(f"positions: {positions:,}   tau {args.tau}   context {args.context}\n")
    print(f"{'g':>3} {'conf%':>7} {'prec%':>7} {'reach%':>7} {'hole%':>7}  {'hole/reach':>10}")
    print("-" * 46)
    for g in range(1, G + 1):
        c, r, h = conf[g] / positions, reach[g] / positions, hole[g] / positions
        p = right[g] / conf[g] if conf[g] else 0
        print(f"{g:>3} {100 * c:>7.1f} {100 * p:>7.1f} {100 * r:>7.1f} {100 * h:>7.1f}  {(h / r if r else 0):>10.2f}")
    extra = hole[2:].sum() / positions
    print(f"\nholed-only anchors per position (offsets 2..{G}): {extra:.2f}")
    print("hole/reach = share of the confidently-correct tokens at offset g that verbatim copying would miss")
    print(f"total time {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
