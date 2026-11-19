"""GPU batch-1 latency floor vs model size, and where an FPGA could beat it (plan: hardware half, after 0.49 ms).

  python size_sweep.py            # run with NOTHING else on the GPU

For a grid of Sudoku-shaped transformers (untrained weights; latency does not depend on the values) it measures
the CUDA-graph batch-1 pass (overhead removed) and counts multiply-adds per pass. It then reports, for assumed
FPGA lane counts, the FPGA pass time and the GPU/FPGA ratio. The lane counts are assumptions until Vivado.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from latency import macs_per_pass, time_pass_graphed
from sudoku import Solver


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", default="32,64,128,192,256,384")
    ap.add_argument("--layers", default="1,2,4,6")
    ap.add_argument("--lanes", default="2048,8192", help="ASSUMED FPGA add/sub lanes")
    ap.add_argument("--mhz", type=float, default=200.0)
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()
    device = torch.device("cuda")
    lanes = [int(x) for x in args.lanes.split(",")]
    x = np.zeros((1, 81), dtype=np.int64)
    rows = []
    print(f"{torch.cuda.get_device_name()}, batch 1, CUDA graph\n")
    print(f"{'d':>4} {'L':>2} {'params':>8} {'MMAC':>7} {'GPU us':>8} " +
          " ".join(f"{'FPGA us@' + str(n):>12} {'ratio':>6}" for n in lanes))
    for d in [int(v) for v in args.dims.split(",")]:
        for L in [int(v) for v in args.layers.split(",")]:
            heads = max(1, min(8, d // 32))
            m = Solver(d, L, heads).to(device).eval()
            n = sum(p.numel() for p in m.parameters())
            macs = macs_per_pass(d, L)
            g = time_pass_graphed(m, x, device, args.reps)
            row = {"d": d, "layers": L, "params": n, "macs": macs, "gpu_s": g, "fpga": {}}
            line = f"{d:>4} {L:>2} {n / 1e6:>7.2f}M {macs / 1e6:>7.1f} {g * 1e6:>8.1f} "
            for k in lanes:
                f = macs / (k * args.mhz * 1e6)
                row["fpga"][k] = {"s": f, "ratio": g / f}
                line += f"{f * 1e6:>12.1f} {g / f:>6.1f} "
            rows.append(row)
            print(line, flush=True)
            del m
            torch.cuda.empty_cache()
    floor = min(r["gpu_s"] for r in rows)
    print(f"\nGPU floor (smallest model): {floor * 1e6:.0f} us")
    for k in lanes:
        ok = [r for r in rows if r["fpga"][k]["ratio"] >= 10]
        big = max(ok, key=lambda r: r["params"]) if ok else None
        print(f"{k} lanes: largest model with >= 10x: " +
              (f"d{big['d']} L{big['layers']} ({big['params'] / 1e6:.2f}M params, {big['macs'] / 1e6:.0f} MMAC)"
               if big else "none"))
    out = Path("runs") / "size_sweep.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
