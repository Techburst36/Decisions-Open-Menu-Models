"""Phase 0 (verdict run) for the MoE->dense family: domain vs form in gpt-oss-120b routing.

Run from the Buffalo folder, ONLY when nothing else is benchmarking (it streams the model):
    pip install --break-system-packages datasets
    python3 ~/projects/Decisions/experiments/speed/phase0_family.py build    # fetch prompts -> prompts.json
    python3 ~/projects/Decisions/experiments/speed/phase0_family.py trace    # route traces (~1 h, resumable)
    python3 ~/projects/Decisions/experiments/speed/phase0_family.py analyze  # the numbers for the LOG

Prompts come from public datasets, 12 per domain, each a different FORM inside its domain:
    code : HumanEvalPack (python, js, cpp, java, go, rust), canonical solutions, newlines kept
    math : GSM8K word problems with worked answers; MATH (LaTeX) problems with solutions
    prose: Wikipedia (wikitext-103), CNN/DailyMail news, TinyStories fiction
Each prompt concatenates items of one source until it reaches >= 250 words.

Fixes versus the pilots:
  * the chat template is excluded: a trace of the 1-character prompt "x" measures how many prefill
    positions the template adds; that many leading positions (and the last 8) are dropped;
  * every comparison is single prompt vs single prompt (no merged domains);
  * the last layer is dropped (the trace records only one position there).
Metrics per layer (routing mass per expert, normalised per prompt):
    mass overlap = sum_e min(p1(e), p2(e)); cosine of the two mass vectors
    within-form, cross-form (same domain, different form), across-domain means
    cov_dom / cov_gen at k = 4 and 16: share of a held-out prompt's mass covered by the top-k experts picked
    from the other prompts of its domain / from all other prompts (leave-one-out). gain = cov_dom - cov_gen.
Pre-registered lines (LOG.md, "side: MoE->dense family, Phase 0"): GO if in the middle third
    across <= within - 0.20 (mass overlap) AND gain(k=4) >= +0.10.
"""
import json
import math
import subprocess
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

MODEL = "/mnt/models/gpt-oss-120b/gpt-oss-120b-MXFP4-00001-of-00002.gguf"
BIN = "./build/bin/bmoe-cli"
OUT = Path("runs/phase0_family")
FLAGS = ["--moe-stream", "-c", "4096", "--io-backend", "io_uring", "--cache-floor-mb", "2048",
         "--cache-mb", "6144", "--temp", "0", "-n", "1"]
MIN_WORDS, PER_FORM_CODE, PER_FORM_MATH, PER_FORM_PROSE = 250, 2, 6, 4


def take_until(items, n_prompts, sep="\n\n"):
    """Concatenate consecutive items into n_prompts texts of >= MIN_WORDS words each."""
    out, cur = [], []
    for it in items:
        it = it.strip()
        if not it:
            continue
        cur.append(it)
        if len(sep.join(cur).split()) >= MIN_WORDS:
            out.append(sep.join(cur))
            cur = []
            if len(out) == n_prompts:
                break
    return out


def build():
    from datasets import load_dataset
    prompts = {}
    for lang in ("python", "js", "cpp", "java", "go", "rust"):
        ds = load_dataset("bigcode/humanevalpack", lang, split="test")
        items = [r["prompt"] + r["canonical_solution"] for r in ds]
        for i, t in enumerate(take_until(items[20:], PER_FORM_CODE, sep="\n\n")):
            prompts[f"code-{lang}_{i}"] = t
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    items = [r["question"] + "\n" + r["answer"] for r in gsm]
    for i, t in enumerate(take_until(items[100:], PER_FORM_MATH)):
        prompts[f"math-gsm8k_{i}"] = t
    items = []
    for subj in ("algebra", "number_theory", "counting_and_probability", "geometry", "intermediate_algebra", "precalculus"):
        ds = load_dataset("EleutherAI/hendrycks_math", subj, split="test")
        items += [r["problem"] + "\n" + r["solution"] for r in ds.select(range(40, 52))]
    for i, t in enumerate(take_until(items, PER_FORM_MATH)):
        prompts[f"math-latex_{i}"] = t
    wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    paras = [r["text"] for r in wiki if len(r["text"].split()) > 120 and not r["text"].strip().startswith("=")]
    for i, t in enumerate(take_until(paras[50:], PER_FORM_PROSE)):
        prompts[f"prose-wiki_{i}"] = t
    news = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True)
    arts = [" ".join(r["article"].split()[:400]) for _, r in zip(range(40), news)]
    for i, t in enumerate(take_until(arts[10:], PER_FORM_PROSE)):
        prompts[f"prose-news_{i}"] = t
    ts = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
    stories = [r["text"] for _, r in zip(range(200), ts)]
    for i, t in enumerate(take_until(stories[20:], PER_FORM_PROSE)):
        prompts[f"prose-fiction_{i}"] = t
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts.json").write_text(json.dumps(prompts, indent=1))
    for k, v in prompts.items():
        print(f"{k:22s} {len(v.split()):4d} words  | {v[:70]!r}")
    print(f"{len(prompts)} prompts -> {OUT / 'prompts.json'}")


def trace_one(name, text):
    path = OUT / f"{name}.csv"
    if path.exists() and path.stat().st_size > 1000:
        return
    print(f"[run ] {name} ({len(text.split())} words)", flush=True)
    r = subprocess.run([BIN, "-m", MODEL, *FLAGS, "--route-trace", str(path), "-p", text],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        sys.exit(f"FAILED {name}:\n{r.stdout[-800:]}")


def trace():
    prompts = json.loads((OUT / "prompts.json").read_text())
    trace_one("_template", "x")
    for name, text in prompts.items():
        trace_one(name, text)
    print("done")


def read_rows(path):
    for line in path.open():
        if line.startswith("#") or line.startswith("turn,"):
            continue
        t = line.strip().split(",")
        if len(t) >= 7 and int(t[1]) == 0:
            yield int(t[2]), int(t[3]), int(t[5]), t[6]


def load(path, skip_head, skip_tail=8):
    rows = list(read_rows(path))
    last = max(s for s, *_ in rows)
    n_layer = max(l for _, l, _, _ in rows) + 1
    mass = defaultdict(lambda: defaultdict(float))
    for s, l, e, w in rows:
        if s < skip_head or s > last - skip_tail or l >= n_layer - 1:
            continue
        mass[l][e] += 1.0 if w in ("nan", "") else float(w)
    out = {}
    for l, d in mass.items():
        z = sum(d.values()) or 1.0
        out[l] = {e: v / z for e, v in d.items()}
    return out, last - skip_head - skip_tail


def overlap(a, b):
    return sum(min(a.get(e, 0.0), b.get(e, 0.0)) for e in set(a) | set(b))


def cosine(a, b):
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return sum(a.get(e, 0.0) * b.get(e, 0.0) for e in a) / (na * nb) if na and nb else 0.0


def cover(target, pool, k):
    agg = defaultdict(float)
    for p in pool:
        for e, v in p.items():
            agg[e] += v
    keep = {e for e, _ in sorted(agg.items(), key=lambda kv: -kv[1])[:k]}
    return sum(v for e, v in target.items() if e in keep)


def analyze():
    tmpl_rows = list(read_rows(OUT / "_template.csv"))
    tmpl = max(s for s, *_ in tmpl_rows)  # positions the template adds around a 1-token prompt
    names = sorted(p.stem for p in OUT.glob("*.csv") if not p.stem.startswith("_"))
    P = []
    for n in names:
        m, used = load(OUT / f"{n}.csv", skip_head=tmpl)
        dom, form = n.split("_")[0].split("-")
        P.append((dom, form, n, m, used))
    layers = sorted(set.intersection(*[set(p[3]) for p in P]))
    print(f"template ~{tmpl} positions skipped; {len(P)} prompts; layers 0-{layers[-1]}; "
          f"tokens used per prompt {min(p[4] for p in P)}-{max(p[4] for p in P)}")
    hdr = f"{'layer':>5} {'wForm':>6} {'xForm':>6} {'across':>6} | {'cosW':>5} {'cosX':>5} {'cosA':>5} | " \
          f"{'dom@4':>6} {'gen@4':>6} {'gain4':>6} | {'dom@16':>6} {'gen@16':>6} {'gain16':>6}"
    print(hdr)
    rows = []
    for l in layers:
        wf, xf, ac, cw, cx, ca = [], [], [], [], [], []
        for a, b in combinations(P, 2):
            o, c = overlap(a[3][l], b[3][l]), cosine(a[3][l], b[3][l])
            if a[0] != b[0]:
                ac.append(o); ca.append(c)
            elif a[1] == b[1]:
                wf.append(o); cw.append(c)
            else:
                xf.append(o); cx.append(c)
        cov = {4: ([], []), 16: ([], [])}
        for i, p in enumerate(P):
            same = [q[3][l] for j, q in enumerate(P) if j != i and q[0] == p[0]]
            allq = [q[3][l] for j, q in enumerate(P) if j != i]
            for k in cov:
                cov[k][0].append(cover(p[3][l], same, k))
                cov[k][1].append(cover(p[3][l], allq, k))
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        r = [l, mean(wf), mean(xf), mean(ac), mean(cw), mean(cx), mean(ca),
             mean(cov[4][0]), mean(cov[4][1]), mean(cov[16][0]), mean(cov[16][1])]
        rows.append(r)
        print(f"{l:>5} {r[1]:6.2f} {r[2]:6.2f} {r[3]:6.2f} | {r[4]:5.2f} {r[5]:5.2f} {r[6]:5.2f} | "
              f"{r[7]:6.2f} {r[8]:6.2f} {r[7]-r[8]:+6.2f} | {r[9]:6.2f} {r[10]:6.2f} {r[9]-r[10]:+6.2f}")
    n = len(rows)
    print("\nthirds   (within = mean of within-form and cross-form, i.e. any two prompts of one domain)")
    for name, part in (("early", rows[: n // 3]), ("middle", rows[n // 3: 2 * n // 3]), ("late", rows[2 * n // 3:])):
        f = lambda i: sum(r[i] for r in part) / len(part)
        within = (f(1) + f(2)) / 2
        print(f"{name:>6}: within-form {f(1):.2f}  cross-form {f(2):.2f}  across {f(3):.2f}  "
              f"(within - across {within - f(3):+.2f})  gain@4 {f(7)-f(8):+.2f}  gain@16 {f(9)-f(10):+.2f}")
    print("\nper domain, middle third: mass covered by the domain's own top-4 / top-16 (held-out)")
    mid = layers[n // 3: 2 * n // 3]
    for dom in sorted({p[0] for p in P}):
        c4, c16 = [], []
        for i, p in enumerate(P):
            if p[0] != dom:
                continue
            same = [q for j, q in enumerate(P) if j != i and q[0] == dom]
            for l in mid:
                c4.append(cover(p[3][l], [q[3][l] for q in same], 4))
                c16.append(cover(p[3][l], [q[3][l] for q in same], 16))
        print(f"  {dom:6s} top-4 {sum(c4)/len(c4):.2f}  top-16 {sum(c16)/len(c16):.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"build": build, "trace": trace, "analyze": analyze}.get(cmd, lambda: sys.exit(__doc__))()
