# Open-Menu Model (OMM) Architecture

## Note from the Author

I first discovered System-1 decision models a little while ago. I found them to be uniquely nifty compared to most LLMs. Then I considered: what if a decision model could just decide between sentences and words? And then came the idea that LLMs, technically, when looking at one forward pass, are kind of doing a decision. They're choosing between a set of options that are among their vocabulary. Decision models, on the other hand, have a much wider potential set of decisions and outputs, but they only make one forward pass. So what if we had a decision model that made more than one forward pass, iterated over itself, and was essentially autoregressive?

That was my first idea, and it paired itself with the fact that I had just freshly discovered FPGAs. A part of me was naively believing that maybe, just maybe, I could shove an extremely fast onboard FPGA decision model that would be autoregressive, choose from a menu, and behave with coarse-to-fine menus like an LLM. Well, that was pretty naive. In starting the tests, I found some properties about the menus, learned more about FPGAs, and eventually found more about iterating over answers. In all of that, though, I actually drifted away from the whole autoregressive decision idea and closed the repo for a while... until recently, when I decided to pick it back up. Once I did, I knew I had to check this final last piece of the architecture that I still hadn't tested: whether a model could be trained to make open-menu decisions autoregressively, choosing between tokens to write or more than tokens. So I set off to find out.

Now, whilst I had this idea, I'm no engineer, no real computer scientist, no ML engineer or architect. I'm just someone with a passion for this and some ideas. Most of the implementation, a lot of it, has been done through the help of AI. In fact, I couldn't be where I am with this project without it, and I fully admit to it. So what follows are the results, sorted by an AI, of code that has been mostly implemented by an AI, led by one human who just had wild ideas. If anything sounds like it's making a claim, take it with a grain of salt and look at the logs. Do with it as you want: ignore it, reject it, break it, play with it.

---

> The documentation, tables, and experimental summaries below this line were organized and written by an AI from the repository's raw experiment logs and JSON outputs.

## Summary of Recorded System & Scope

This repository contains the code, pre-registered protocols, raw evaluation JSONs, and logs for experiments `09_disjoint_menu` through `12e_hardening` (anchored at commit `a7d6ff3`). The evaluated architecture modifies a frozen pretrained causal language model with three trainable components:

1. **Independent calibrated sigmoid head (`S2`):** Scores vocabulary tokens independently with a frozen `W_vocab` and a learned linear context bias `b(q_t) = w_b^T q_t + b_0`, yielding a residual probability mass `P(NULL) = clip(1 - Σ_{m ∈ M} p_m, 0, 1)` over any runtime menu `M`.
2. **Disjoint Option-LoRA encoder (`B1`):** Encodes runtime option text (tool definitions, text spans, or steering descriptions) through frozen lower layers plus a separate top-layer LoRA adapter into a single vector `e_m` per option, using `0` menu tokens in the prompt.
3. **Continuous re-injection adapter (`R_in`):** Projects a selected option vector `e_{m*}` into a single input embedding slot appended prior to generation.

- **Experimental Report:** [OMM_REPORT.md](OMM_REPORT.md)
- **Chronological Lab Log:** [LOG.md](LOG.md)
- **Environment & Package Pins:** [ENV.md](ENV.md) and [requirements-lock.txt](requirements-lock.txt)

---

## Headline Results (`omm-v1.0`, commit `a7d6ff3`)

All values below are read directly from the tracked JSON outputs in `experiments/12a_unified_loop/runs/` and `experiments/12e_hardening/runs/`. Multi-seed standard deviations use sample standard deviation (`ddof=1`).

| Experiment / Check | Backbone & Scale | Measured Outcomes | Pre-Registered Verdict |
|---|---|---|---|
| **H4: 3-Seed Reproducibility** ([`h4_multiseed_12a.json`](experiments/12e_hardening/runs/h4_multiseed_12a.json)) | `Qwen2.5-0.5B` (`494M`, `16.8M` trainable, seeds `0, 1337, 2027`) | **LM metrics vs. `P1_multi`:** WT103 NLL ratio `0.9986×` (`2.7714 ± 0.0008`), TinyStories ratio `0.9924×` (`1.5994 ± 0.0009`), `E[Σp] = 0.9925`. **M2 unseen tools (94 held-out):** 16-way Top-1 `91.6% ± 2.5%` (AUROC `0.9891`), Prose NULL AUROC `0.9920`, Deleted-Tool NULL AUROC `0.8732`, valid JSON `95.0%` (`3/3`), max menu-order diff `0.0`. **M3 silent steering (600 rollouts/seed):** diagonal `95.8% ± 1.8%`, off-diagonal `0.39%`, max control `1.22%`, post-`R_in` `E[Σp] = 0.9812`. | **PASS (4/4)** (`M3 min ≥ 90.0%`, `M2 min ≥ 88.0%`, `std ≤ 3.0 pp`, LM ratio `≤ 1.01×` & order diff `0` met on all 3 seeds) |
| **H2: Prompted Baselines & Efficiency** ([`h2_prompted_baseline.json`](experiments/12e_hardening/runs/h2_prompted_baseline.json)) | `Qwen2.5-0.5B-Instruct` (`P-Zero`, `P-LoRA`) vs. `OMM 12a` | **Prompt & batch-1 latency:** `0.0` menu prompt tokens vs. `402.6` (`P-LoRA`, `-100.0%`) and `445.6` (`P-Zero`); `55.2` vs. `457.8` total prompt tokens (`-87.94%`); mean decision latency `73.8 ms (cached menu)` vs. `348.6 ms` (`P-LoRA`, `4.72×` faster; `136.4 ms` including cold 16-tool encoding); `0` truncated prompts. **Task comparison:** M2 unseen ranking `92.6%` (`OMM`) vs. `81.9%` (`P-LoRA`) / `21.6%` (`P-Zero`); M2 valid JSON `95.0%` vs. `83.0%` / `12.5%`; M3 diagonal `97.2%` vs. `92.7%` / `41.0%`; M2 Deleted-Tool NULL accuracy `79.8%` raw / `67.2%` H1 (`OMM`, AUROC `0.8539`) vs. `67.4%` (`P-LoRA`, AUROC `0.8683`) and `81.7%` (`P-Zero`, step-0 AUROC `0.5002`, positive-query abstain rate `76.0%`); M4 joint success `69.3%` raw / `70.7%` H1 (`OMM`) vs. `81.0%` (`P-LoRA`) / `28.7%` (`P-Zero`). | **FAIL** (failed pre-registered gate `OMM Deleted-Tool NULL accuracy > P-Zero`: `79.8%` raw and `67.2%` H1 `< 81.7%`; all other 7 sub-gates passed) |
| **H3: 6.2× Scale & 2nd Model Family** ([`h3_scale_backbone2.json`](experiments/12e_hardening/runs/h3_scale_backbone2.json)) | `SmolLM3-3B-Base` (`3.08B`, `64.0M` trainable, GQA+NoPE, seed `0`) | **H3a (`P1_multi`):** WT103 NLL `2.2885` (`0.878×` P0), `E[Σp] = 0.9915`, Uniform drift `0.40 pp`, Hard-Ban AUROC `0.9854`. **H3b M1–M3:** M2 unseen 16-way Top-1 `85.7%` (AUROC `0.9838`), Prose NULL AUROC `0.9975`, Deleted-Tool NULL AUROC `0.8586`, valid JSON `99.5%`, param-key hit `77.9%`; M3 steering diagonal `99.0%` (`5/6` modes at `100%`), off-diagonal `0.0%`, all 3 causality controls `0.0%`, post-`R_in` `E[Σp] = 0.9982`. **H3b M4:** `68.3%` raw / `68.0%` H1 dev-calibrated. | **H3a PASS; H3b 3/4 PASS** (M1, M2, M3 passed; M4 failed `< 70%` threshold) |
| **M4: Autonomous Closed Loop** ([`h1_calibration.json`](experiments/12e_hardening/runs/h1_calibration.json), [`h3_scale_backbone2.json`](experiments/12e_hardening/runs/h3_scale_backbone2.json), [`h4_multiseed_12a.json`](experiments/12e_hardening/runs/h4_multiseed_12a.json)) | `Qwen2.5-0.5B` (3 seeds) & `SmolLM3-3B` (seed `0`) | End-to-end Select → Re-Inject → Generate across 300 mixed turns (zero teacher forcing): `66.3% ± 3.2%` raw (`66.7% ± 3.8%` H1 best; seed 0 `69.3%` raw / `70.7%` H1 VarA) on 0.5B; `68.3%` raw (`68.0%` H1) on 3B; `81.0%` for `P-LoRA`. Breakdowns logged a `-3.20` logit seen-vs-unseen tool shift (`H1`) and lower cued-steering joint success than routing accuracy (`97%` route → `58%` joint on 3B; `97%` → `45%` on 0.5B seed `2027`). | **FAIL** (`< 75%` gate on 0.5B; `< 70%` gate on 3B; see [OMM_REPORT.md §7](OMM_REPORT.md#7-limitations--open-problems)) |

> **Post-hoc eval-only diagnostics** ([`posthoc_diagnostics.json`](experiments/12e_hardening/runs/posthoc_diagnostics.json), non-preregistered): at `M = 94` unseen tools, observed Top-1 was `83.4%` (0.5B) and `69.4%` (3B) with rank AUROC `> 0.99`, while Deleted-Tool AUROC was higher under `1 - max p` and `Π(1 - p)` than under `clip(1 - Σp)`; on multi-turn continuations, leaving `R_in` in Turn 1's KV cache yielded `+0.33 pp` (0.5B) and `-2.67 pp` (3B) Turn-2 mode-fire delta relative to evicted `R_in`, alongside `+18.33 pp` (0.5B) and `+22.67 pp` (3B) premature-`<EOS>` empty Turn-2 responses (reduced to `0.0%` / `1.0%` when the `R_in` KV slot was omitted). Details in [OMM_REPORT.md §6](OMM_REPORT.md#6-post-hoc-eval-only-diagnostics).

---

## Conversion Procedure Used in `12a` and `H3`

The two pretrained backbones evaluated in `12a` and `H3` were converted using the following two-stage procedure without modifying base weights:

1. **Stage 1 — Multi-Domain `S2` Conversion (`P1_multi` / `H3a`):**
   - Keep base weights and `W_vocab` frozen. Attach a context LoRA (`ctx`-LoRA, `r=16, α=32` on attention and MLP projections) and a linear context-bias head `b(q_t) = w_b^T q_t + b_0` (`d + 1` scalars).
   - Initialize `(w_b, b_0)` via float64 ridge regression on `8,192` frozen hidden states with target `-logsumexp(W_vocab q_t)` (recorded pre-training `R² = 0.852` on Qwen2.5-0.5B, `0.984` on SmolLM3-3B).
   - Train `ctx`-LoRA and `b_head` for `2,000` steps with chunked summed binary cross-entropy (`S2`) over a balanced 4-domain mixture (WikiText-103, TinyStories train, `the-stack-smol-xl` code, `GSM8K + SciQ`).
   - Compute `P(NULL | c, M)` from unallocated probability mass: `clip(1 - Σ_{m ∈ M} p_m, 0, 1)` (or `Π_{m ∈ M}(1 - p_m)` / `1 - max_{m ∈ M} p_m`).

2. **Stage 2 — Frozen-Trunk Option-LoRA (`B1`) + Re-Injection (`R_in`) (`12a` / `H3b`):**
   - Warm-start from Stage 1 and attach a disjoint Option-LoRA (`opt`-LoRA, `r=8`) to the top 6 layers (`layers 18..23` on 24-layer Qwen2.5-0.5B; `layers 30..35` on 36-layer SmolLM3-3B), keeping lower layers and `W_vocab` frozen during option encoding.
   - Pool option descriptions via `BidirectionalOptionHead` (using frozen corpus hidden-state `h_mean` and `h_std` buffers) and `SingleVecOptionHead` to produce `e_m ∈ R^d`, scored via `σ(e_m^T q_t + b_opt)`.
   - Add `ContinuousReinjectionAdapter` `R_in(e_m)` initialized to the base model's `embed_tokens` RMS, appended as one continuous input embedding slot before decoding.
   - Train for `3,000` steps across the 5 microbatched losses (`L_tok_s2`, `L_tool_menu`, `L_steer_menu`, `L_tool_reinj`, `L_steer_reinj`), asserting zero gradient flow from option encoding into `W_vocab`, frozen lower layers, and `ctx`-LoRA at step 0.

**Reference Implementations in This Repository:**
- **RoPE backbone (`Qwen2.5-0.5B`, 24 layers, `opt_split_layer=18`):** [experiments/12a_unified_loop/model.py](experiments/12a_unified_loop/model.py), [train_p1_multi.py](experiments/12a_unified_loop/train_p1_multi.py), [train_12a.py](experiments/12a_unified_loop/train_12a.py)
- **GQA + NoPE backbone (`SmolLM3-3B-Base`, 36 layers, `opt_split_layer=30`, adapter-safe gradient checkpointing, `7.47 GiB` peak VRAM):** [experiments/12e_hardening/h3_scale_backbone2.py](experiments/12e_hardening/h3_scale_backbone2.py)

---

## Quick Verification (from Release Weights)

The `omm-v1.0` release assets provide FP32 adapter-only Safetensors (`64.1 MiB` for Qwen2.5-0.5B `12a`, `244.2 MiB` for SmolLM3-3B `H3b`; base models are downloaded from Hugging Face), `.meta.json` sidecars, and `SHA256SUMS.txt`.

```bash
# 1. Create environment & install minimal dependencies (see requirements-lock.txt for exact pins)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Place downloaded omm-v1.0 release assets in release_assets/omm-v1.0/ and verify checksums
(cd release_assets/omm-v1.0 && sha256sum -c SHA256SUMS.txt)

# 3. Unpack Safetensors + metadata sidecars into default repo checkpoint paths (+ Stage-1 audit JSONs)
.venv/bin/python experiments/12e_hardening/export_release_safetensors.py --unpack all

# 4. Cache ungated base HF models & build deterministic offline evaluation splits
.venv/bin/python experiments/12e_hardening/preflight_download.py \
    --models Qwen/Qwen2.5-0.5B HuggingFaceTB/SmolLM3-3B-Base
.venv/bin/python experiments/01_unified_menu/prep.py --download
.venv/bin/python experiments/11b_pretrained_s2/prep_data.py --stage export
.venv/bin/python experiments/11b_pretrained_s2/prep_data.py --stage tokenize
.venv/bin/python experiments/12c_hardening/prep_ood.py --stage export
.venv/bin/python experiments/12c_hardening/prep_ood.py --stage tokenize
.venv/bin/python experiments/12a_unified_loop/download_raw.py
.venv/bin/python experiments/12a_unified_loop/prep_data.py
.venv/bin/python experiments/12e_hardening/h3_prep_smollm3.py

# 5. Run eval-only verification on both released models (zero training)
.venv/bin/python experiments/12a_unified_loop/eval.py
.venv/bin/python experiments/12e_hardening/h1_calibration.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
    experiments/12e_hardening/h3_scale_backbone2.py --stage h3b --skip-h3b
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
    experiments/12e_hardening/posthoc_diagnostics.py
```

---

## Full Reproduction (from Fresh Clone)

Commands to retrain `12a_unified_loop` and run `12e_hardening` Checks H1–H4 plus post-hoc diagnostics from scratch on a single 10 GiB+ CUDA GPU (recorded hardware/software in [ENV.md](ENV.md)):

```bash
# 1. Environment + cache all 3 ungated HF models
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python experiments/12e_hardening/preflight_download.py \
    --models Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-0.5B-Instruct HuggingFaceTB/SmolLM3-3B-Base

# 2. Prepare all deterministic offline datasets
.venv/bin/python experiments/01_unified_menu/prep.py --download
.venv/bin/python experiments/11b_pretrained_s2/prep_data.py --stage export
.venv/bin/python experiments/11b_pretrained_s2/prep_data.py --stage tokenize
.venv/bin/python experiments/12c_hardening/prep_ood.py --stage export
.venv/bin/python experiments/12c_hardening/prep_ood.py --stage tokenize
.venv/bin/python experiments/12a_unified_loop/download_raw.py
.venv/bin/python experiments/12a_unified_loop/prep_data.py
.venv/bin/python experiments/12e_hardening/h3_prep_smollm3.py

# 3. Train & evaluate Experiment 12a (Stage 1 P1_multi -> Stage 2 unified loop, seed 0)
.venv/bin/python experiments/12a_unified_loop/train_p1_multi.py
.venv/bin/python experiments/12a_unified_loop/train_12a.py
.venv/bin/python experiments/12a_unified_loop/eval.py

# 4. Run Hardening Checks H1–H4 + Post-Hoc Diagnostics
.venv/bin/python experiments/12e_hardening/h1_calibration.py
.venv/bin/python experiments/12e_hardening/h2_prompted_baseline.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
    experiments/12e_hardening/h3_scale_backbone2.py --stage all --resume
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
    experiments/12e_hardening/h4_multiseed_12a.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python \
    experiments/12e_hardening/posthoc_diagnostics.py
```

---

## Earlier Archives (`00`–`08`, `SPEED_WALL.md`)

Prior work in this repository — `experiments/00_menu_oracle` through `experiments/08_parallel_dsl` and the inference-throughput notes in [SPEED_WALL.md](SPEED_WALL.md) — remains unmodified alongside the complete [LOG.md](LOG.md) to preserve git history and commit SHAs. The Open-Menu Model series starts at [`experiments/09_disjoint_menu`](experiments/09_disjoint_menu).
