#!/usr/bin/env python3
"""Verification walk: how much of the menu's gain does the trained LM itself agree with?

Loads a trained model (any mode) and walks held-out stories like train.py, but instead
of a cheap option head it *verifies* every candidate with the LM, as speculative
decoding does: run the LM over context + candidate, accept the candidate's tokens for
as long as each one is the LM's own greedy choice, then add the LM's next greedy token.
The emitted text is exactly what greedy decoding would produce, so quality is fixed;
only tokens per step changes. Scoring credits the correct prefix of a wrong emission
(as speculative decoding does), so errors per 1k tokens should match the LM's own.

  python verify.py --run runs/lm5m_v2

Compare tokens_per_step with the oracle on the same menus (ceiling) and with the
cheap head's numbers from the menu run.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from menus import Vocab, build_menu, build_store
from train import Decider, autocast, split_docs


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory containing model.pt")
    ap.add_argument("--walk-tokens", type=int, default=20000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    ck = torch.load(Path(args.run) / "model.pt", map_location=device)
    a = ck["args"]
    data = Path(a["data"])
    V = len(Vocab.load(data / "vocab.json"))
    model = Decider(V, a["d"], a["layers"], a["heads"], a["seq"], a["span"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    T, K, L, C = a["seq"], a["k"], a["span"], a["context"]

    z = np.load(data / "data.npz")
    t0 = time.time()
    store = build_store(z["store_ids"].astype(np.int64), C, L)
    docs = split_docs(z["val_stream"])
    print(f"store ready ({time.time() - t0:.0f}s), walking ...", flush=True)

    steps = correct = tokens = oracle = 0
    accepted_hist = np.zeros(L + 2, dtype=np.int64)
    for doc in docs:
        pos = 1
        while pos < len(doc) and tokens < args.walk_tokens:
            ctx = doc[max(0, pos - (T - L)):pos]
            menu = build_menu(store, doc[:pos], K, L, C)
            truth = doc[pos:pos + L + 1]
            # always include the bare context, so a step with an empty menu is a plain LM step
            seqs = [ctx] + [ctx + list(c) for c in menu]
            n = max(len(s) for s in seqs)
            x = torch.zeros(len(seqs), n, dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                x[i, :len(s)] = torch.tensor(s, device=device)
            with autocast(device):
                g = model.vocab_logits(model.hidden(x)).argmax(-1)   # greedy token after each position
            base = len(ctx) - 1
            emit = [int(g[0, base])]                                  # LM's own next token
            for i, c in enumerate(menu, start=1):
                out = [int(g[i, base])]
                for j, t in enumerate(c):
                    if t != out[-1]:
                        break
                    out.append(int(g[i, base + j + 1]))               # bonus: LM's token after the accepted one
                if len(out) > len(emit):
                    emit = out
            accepted_hist[len(emit)] += 1
            oracle += max([1] + [len(_lcp(m, truth)) for m in menu])
            steps += 1
            ok = len(_lcp(emit, truth))
            if ok == len(emit):
                correct += 1
                tokens += ok
                pos += ok
            else:  # credit the correct prefix, then one wrong token (teacher-forced past it)
                tokens += ok + 1
                pos += ok + 1
        if tokens >= args.walk_tokens:
            break

    res = {"run": args.run, "verify_steps": steps, "verify_tokens": tokens,
           "verify_tokens_per_step": tokens / steps, "verify_step_accuracy": correct / steps,
           "verify_errors_per_1k_tokens": 1000 * (steps - correct) / tokens,
           "oracle_tokens_per_step_same_menus": oracle / steps,
           "emitted_length_histogram": {str(i): int(v) for i, v in enumerate(accepted_hist) if v},
           "seconds": time.time() - t0}
    (Path(args.run) / "verify.json").write_text(json.dumps(res, indent=2))
    for k, v in res.items():
        print(f"{k:>34}: {v:.4f}" if isinstance(v, float) else f"{k:>34}: {v}")


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


if __name__ == "__main__":
    main()
