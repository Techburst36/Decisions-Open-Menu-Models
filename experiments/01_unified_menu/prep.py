#!/usr/bin/env python3
"""Prepare data for experiment 01.

Splits documents into three disjoint sets:
  store : indexed by a suffix array; the static menu draws from it
  train : the models train on it (menus never draw from the training document
          itself except earlier tokens of the same document, which is legitimate context)
  val   : held out for LM loss, the decider walk, and generation prompts

Then precomputes menus at sampled positions of every training chunk.

  python prep.py --download                      # TinyStories V2 (first ~300 MB)
  python prep.py --input my_stories.txt          # any text; docs split on <|endoftext|> or lines
"""
import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np

from menus import BOUNDARY, EOS, Vocab, build_menu, build_store, menu_array

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"


def download(path, max_bytes):
    print(f"downloading first {max_bytes / 1e6:.0f} MB of TinyStories V2 ...")
    with urllib.request.urlopen(URL) as r, open(path, "wb") as f:
        got = 0
        while got < max_bytes:
            chunk = r.read(min(1 << 20, max_bytes - got))
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)


def read_docs(path, max_bytes, sep):
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read(max_bytes)
    docs = text.split(sep) if sep in text else text.split("\n")
    if len(text) >= max_bytes:
        docs = docs[:-1]  # last document was cut off by the byte limit
    return [d.strip() for d in docs if d.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="text file (default: data/raw.txt, downloaded with --download)")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--max-bytes", type=int, default=300_000_000)
    ap.add_argument("--doc-sep", default="<|endoftext|>")
    ap.add_argument("--out", default="data/tinystories")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--val-docs", type=int, default=1000)
    ap.add_argument("--store-tokens", type=int, default=5_000_000)
    ap.add_argument("--train-tokens", type=int, default=20_000_000)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--menu-pos", type=int, default=8, help="menu positions sampled per training chunk")
    ap.add_argument("--k", type=int, default=8, help="candidates per menu")
    ap.add_argument("--span", type=int, default=8, help="max tokens per candidate")
    ap.add_argument("--context", type=int, default=16, help="context tokens used for store matching")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.input) if args.input else out / "raw.txt"
    if args.download and not src.exists():
        download(src, args.max_bytes)
    t0 = time.time()
    docs = read_docs(src, args.max_bytes, args.doc_sep)
    random.Random(args.seed).shuffle(docs)
    print(f"{len(docs):,} documents")

    val_docs, rest = docs[:args.val_docs], docs[args.val_docs:]
    vocab = Vocab.build(rest[:200_000], args.vocab)
    vocab.save(out / "vocab.json")

    store, train = [], []
    n_store = n_train = 0
    for d in rest:
        ids = vocab.encode(d)
        if n_store < args.store_tokens:
            store.append(ids)
            n_store += len(ids)
        elif n_train < args.train_tokens:
            train.append(ids)
            n_train += len(ids) + 1
        else:
            break
    if not train:
        raise SystemExit("no training documents left after filling the store; lower --store-tokens")
    val = [vocab.encode(d) for d in val_docs]
    unk = sum(i == 1 for d in train for i in d) / max(1, n_train)
    print(f"store {n_store:,} tokens / {len(store):,} docs   train {n_train:,} tokens / {len(train):,} docs"
          f"   val {len(val):,} docs   vocab {len(vocab)}   unk rate {unk:.2%}")

    store_ids = np.fromiter((t for d in store for t in (*d, BOUNDARY)), dtype=np.int64)
    S = build_store(store_ids, args.context, args.span)
    print(f"store indexed ({time.time() - t0:.0f}s)")

    stream = np.fromiter((t for d in train for t in (*d, EOS)), dtype=np.int64)
    T = args.seq
    n_chunks = (len(stream) - 1) // T
    chunks = np.stack([stream[i * T:i * T + T + 1] for i in range(n_chunks)])
    P, K, L = args.menu_pos, args.k, args.span
    rng = np.random.default_rng(args.seed)
    mpos = np.zeros((n_chunks, P), dtype=np.int16)
    mcand = np.zeros((n_chunks, P, K, L), dtype=np.int16)
    mlen = np.zeros((n_chunks, P, K), dtype=np.int8)
    hit = 0
    for c in range(n_chunks):
        ch = chunks[c]
        qs = np.sort(rng.choice(np.arange(2, T), size=P, replace=False))
        eos_at = np.nonzero(ch == EOS)[0]
        for j, q in enumerate(qs):
            prev = eos_at[eos_at < q]
            start = prev[-1] + 1 if len(prev) else 0
            menu = build_menu(S, ch[start:q], K, L, args.context)
            arr, lens = menu_array(menu, K, L)
            mpos[c, j] = q
            mcand[c, j] = arr
            mlen[c, j] = lens
            truth = ch[q:q + L]
            hit += any(len(m) >= 2 and len(truth) >= 2 and m[:2] == tuple(truth[:2]) for m in menu)
        if (c + 1) % 2000 == 0 or c + 1 == n_chunks:
            done = (c + 1) / n_chunks
            el = time.time() - t0
            print(f"  menus {c + 1:,}/{n_chunks:,}  ({el:.0f}s elapsed, ~{el / done - el:.0f}s left)", flush=True)
    print(f"menu positions where a candidate matches >= 2 tokens: {hit / (n_chunks * P):.1%}")

    vstream = np.fromiter((t for d in val for t in (*d, EOS)), dtype=np.int64)
    nv = (len(vstream) - 1) // T
    vchunks = np.stack([vstream[i * T:i * T + T + 1] for i in range(nv)])

    np.savez(out / "data.npz", chunks=chunks.astype(np.int16), mpos=mpos, mcand=mcand, mlen=mlen,
             val_chunks=vchunks.astype(np.int16), val_stream=vstream.astype(np.int32),
             store_ids=store_ids.astype(np.uint32))
    (out / "meta.json").write_text(json.dumps(vars(args), indent=2))
    print(f"saved {out / 'data.npz'}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
