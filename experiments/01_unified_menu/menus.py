"""Shared pieces for experiment 01: tokenizer, store, and menu construction.

A menu is a list of candidate continuations (tuples of token ids, length >= 2),
drawn from the static store (suffix array over a held-apart corpus) and from
earlier in the current document. Single tokens are not listed: the vocabulary is
always part of the unified menu, so a 1-token candidate adds nothing.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "00_menu_oracle"))
from menu_oracle import BOUNDARY, TOKEN_RE, Store  # noqa: E402

PAD, UNK, EOS = 0, 1, 2

# code: identifiers split into parts (snake_case, camelCase, ACRONYMS), single digits,
# newline+indent as one token, spaces attached to the next piece
CODE_TOKEN_RE = re.compile(r"\n[ \t]*|[ \t]*(?:[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d|_+|[^\w\s]|\w)|[ \t]+")
PATTERNS = {"text": TOKEN_RE, "code": CODE_TOKEN_RE}
SPECIALS = ["<pad>", "<unk>", "<eos>"]


class Vocab:
    def __init__(self, itos, kind="text"):
        self.itos = list(itos)
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.kind = kind
        self.pattern = PATTERNS[kind]

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, texts, size, kind="text"):
        pat = PATTERNS[kind]
        counts = Counter()
        for t in texts:
            counts.update(pat.findall(t))
        return cls(SPECIALS + [w for w, _ in counts.most_common(size - len(SPECIALS))], kind)

    def encode(self, text):
        get = self.stoi.get
        return [get(t, UNK) for t in self.pattern.findall(text)]

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i == UNK:
                out.append(" ⁇")
            elif i > EOS:
                out.append(self.itos[i])
        return "".join(out)

    def save(self, path):
        data = self.itos if self.kind == "text" else {"kind": self.kind, "itos": self.itos}
        Path(path).write_text(json.dumps(data, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if isinstance(data, list):
            return cls(data)
        return cls(data["itos"], data["kind"])


def build_store(store_ids, context, span):
    """store_ids: uint32/int64 array with BOUNDARY between documents."""
    return Store(np.asarray(store_ids, dtype=np.int64), depth=context + span)


def self_candidates(doc, k, span, orders=(8, 4, 2, 1)):
    """Continuations of the longest suffix of `doc` that occurred earlier in `doc`.
    Most recent occurrence first. Never looks past the end of `doc`."""
    doc = np.asarray(doc)
    n = len(doc)
    for m in orders:
        if n < m + 1:
            continue
        key = doc[n - m:]
        # windows ending strictly before n: start s in [0, n-m-1], window doc[s:s+m]
        win = np.lib.stride_tricks.sliding_window_view(doc[:n - 1], m)
        hits = np.nonzero((win == key).all(axis=1))[0]
        if len(hits) == 0:
            continue
        out, seen = [], set()
        for s in hits[::-1]:
            p = s + m
            cont = tuple(int(t) for t in doc[p:min(p + span, n)])
            if len(cont) >= 2 and cont not in seen:
                seen.add(cont)
                out.append(cont)
                if len(out) == k:
                    break
        if out:
            return out, m
    return [], 0


def build_menu(store, doc, k, span, context, samples=64, use_self=True):
    """Menu for predicting what comes after `doc` (token ids of the current document so far)."""
    ctx = np.asarray(doc[-context:], dtype=">u4").tobytes() if len(doc) else b""
    st, ms = store.menu(ctx, k, span, samples) if ctx else ([], 0)
    st = [tuple(int(t) for t in np.frombuffer(c, dtype=">u4")) for c in st]
    st = [c for c in st if len(c) >= 2]
    dy, md = self_candidates(doc, k, span) if use_self else ([], 0)
    first, second = (dy, st) if md and md >= ms else (st, dy)
    out, seen = [], set()
    for c in first + second:
        if c not in seen:
            seen.add(c)
            out.append(c)
            if len(out) == k:
                break
    return out


def menu_array(menu, k, span):
    """List of tuples -> (k, span) int array padded with PAD, and lengths (k,)."""
    arr = np.zeros((k, span), dtype=np.int64)
    lens = np.zeros(k, dtype=np.int64)
    for i, c in enumerate(menu[:k]):
        c = c[:span]
        arr[i, :len(c)] = c
        lens[i] = len(c)
    return arr, lens
