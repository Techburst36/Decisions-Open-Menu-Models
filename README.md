# Open-Menu Model (OMM) Architecture

## Note from the Author

I first discovered System-1 decision models a little while ago. I found them to be uniquely nifty compared to most LLMs. Then I considered: what if a decision model could just decide between sentences and words? And then came the idea that LLMs, technically, when looking at one forward pass, are kind of doing a decision. They're choosing between a set of options that are among their vocabulary. Decision models, on the other hand, have a much wider potential set of decisions and outputs, but they only make one forward pass. So what if we had a decision model that made more than one forward pass, iterated over itself, and was essentially autoregressive?

That was my first idea, and it paired itself with the fact that I had just freshly discovered FPGAs. A part of me was naively believing that maybe, just maybe, I could shove an extremely fast onboard FPGA decision model that would be autoregressive, choose from a menu, and behave with coarse-to-fine menus like an LLM. Well, that was pretty naive. In starting the tests, I found some properties about the menus, learned more about FPGAs, and eventually found more about iterating over answers. In all of that, though, I actually drifted away from the whole autoregressive decision idea and closed the repo for a while... until recently, when I decided to pick it back up. Once I did, I knew I had to check this final last piece of the architecture that I still hadn't tested: whether a model could be trained to make open-menu decisions autoregressively, choosing between tokens to write or more than tokens. So I set off to find out.

Now, whilst I had this idea, I'm no engineer, no real computer scientist, no ML engineer or architect. I'm just someone with a passion for this and some ideas. Most of the implementation, a lot of it, has been done through the help of AI. In fact, I couldn't be where I am with this project without it, and I fully admit to it. So what follows are the results, sorted by an AI, of code that has been mostly implemented by an AI, led by one human who just had wild ideas. If anything sounds like it's making a claim, take it with a grain of salt and look at the logs. Do with it as you want: ignore it, reject it, break it, play with it.

---

> The documentation, tables, and experimental summaries below this line were organized and written by an AI from the repository's raw experiment logs and JSON outputs.

## Summary of Recorded System & Scope

This repository contains the code, pre-registered protocols, raw evaluation JSONs, and logs for experiments `09_disjoint_menu` through `12f_v1_1_fixes` (`v1.0` anchor `a7d6ff3`; `v1.1` pre-registered closure `596a033` / `a96effa` through `2540da3` / `a1c18fc`). The evaluated architecture modifies a frozen pretrained causal language model with three trainable components:

1. **Independent calibrated sigmoid head (`S2`):** Scores vocabulary tokens independently with a frozen `W_vocab` and a learned linear context bias `b(q_t) = w_b^T q_t + b_0`, yielding a residual probability mass `P(NULL) = clip(1 - Σ_{m ∈ M} p_m, 0, 1)` (or `Π(1 - p_m)` / `1 - max p_m`) over any runtime menu `M`.
2. **Disjoint Option-LoRA encoder (`B1`):** Encodes runtime option text (tool definitions, parameter options, text spans, or steering descriptions) through frozen lower layers plus a separate top-layer LoRA adapter into a single vector `e_m` per option, using `0` menu tokens during routing.
3. **Post-selection conditioning (`R_in` + `12f` tool-schema mechanisms):** Projects a selected option vector `e_{m*}` into one continuous input embedding slot `R_in(e_{m*})` for behavioral steering (`0` text). For unseen-tool JSON argument generation, `12f` evaluated two schema-binding mechanisms on `Qwen2.5-0.5B`: lazy selected-tool parameter hydration (`unified_12f_v5_fork2`, mean `9.49` tokens) and zero-text recursive Level-2 parameter menus (`unified_12f_v6_level2`, `0.0` schema tokens).

- **Experimental Report:** [OMM_REPORT.md](OMM_REPORT.md) (see [§8](OMM_REPORT.md#8-experiment-12f_v1_1_fixes-v11-closure--8-section-audit) for the full 8-section `12f` audit and [§9](OMM_REPORT.md#9-scope--known-limitations-v11-status) for scope and limitations)
- **Chronological Lab Log:** [LOG.md](LOG.md)
- **Environment & Package Pins:** [ENV.md](ENV.md) and [requirements-lock.txt](requirements-lock.txt)

---

## Headline Results (`v1.1` Closure — `12f_v1_1_fixes`, Commits `a96effa`–`a1c18fc`)

All `12f` runs below are single-seed (`seed = 0`) on `Qwen/Qwen2.5-0.5B` (`16.80M` trainable params, warm-started from `P1_multi`), evaluated on `glaive_splits_aligned.json` (`100.0%` $T \subseteq C$, versioned interfaces, `80` family-disjoint test families) with clean-git startup checks and `dev`-only threshold calibration. Per the pre-registered selection rule in `LOG.md` (`2540da3` / `a1c18fc`), **`unified_12f_v5_fork2` is retained as the sole v1.1 headline checkpoint**; `unified_12f_v6_level2` is reported alongside as the zero-text recursive parameter-menu run (`3/4` gates PASS; Gate 3 FAIL due to Level-1 `dev` scalar thresholds `tau_steer* = -0.30` and `tau_tool* = -3.80`, with `98.0%` valid JSON / `98.0%` exact key match on fired oracle arms b/c and `100.0%` $T \subseteq C$ by construction).

| Metric | `12a` v1.0 (`s0`)* | `12e H2 P-LoRA` (`s0`)* | `12f_v5_fork2` (`s0`)† | `12f_v6_level2` (`s0`)† |
|---|---|---|---|---|
| **Prompt Menu / Hydrated Schema Tokens (`M=16`)** | `0.0` | `402.58` | `0.0` / `9.49` | `0.0` / `0.0` |
| **M1 `WT103` / `TinyStories` norm S2 NLL** | `2.7713` / `1.5985` | — | `2.7730` / `1.6028` | `2.7735` / `1.6034` |
| **M3 Neutral 6×6 Diag / Off-Diag (`n=600`)** | `97.17%` / `0.23%` | `92.67%` / `0.03%` | `90.00%` / `0.73%` | `95.17%` / `0.10%` |
| **Sec 5 Suffix-Cue 2×2 (3-mode S+V)** | — | — | `17/18` (`6/6` `NUM`) | `18/18` (`6/6` `NUM`) |
| **M4 Autonomous Joint (`n=300`)** | `69.33%` (`70.67%` H1) | `81.00%`* | `92.33%`† | `86.33%`† |
| — `tool_pos` / `null_all` / `steer_cued` (`n=100` ea.) | `59%` / `83%` / `66%` | `82%` / `76%` / `85%` | `99%` / `83%` / `95%` | `91%` (`98%`‡) / `86%` / `82%` |
| **Sec 2 Key-Swap `A/B` & Paraphrase `A/A'` (`n=12`)** | — | — | `12/12` & `12/12` | `12/12` & `12/12` |
| **Sec 8 Merged Batch-1 `M=16` Stage 2 / S2+3 / E2E** | `73.85 ms` *(unmerged)* | `348.58 ms` *(dec)* / — / — | `44.05` / `93.13` / `967.72 ms` | `54.58` / `297.31` / `1,038.10 ms` |

*\*Apples-to-oranges note:* `12a` v1.0 and `12e H2 P-LoRA` used `glaive_splits.json` (`94` test tools, `53.49%` test $T \not\subseteq C$, non-family-disjoint menus) and valid-JSON scoring in M4 `tool_pos`; `P-LoRA` was not retrained on `glaive_splits_aligned.json` and its `348.58 ms` timing covers decision tokens only (`4.76` tok). †`12f` runs used `glaive_splits_aligned.json` (`100%` $T \subseteq C$, `80` test families) and strict no-duplicate-key JSON + $T \subseteq C$ scoring. ‡`v6_level2` `tool_pos` oracle arms (b)/(c): `98.0%` valid JSON, `98.0%` exact key match, `100.0%` $T \subseteq C$ on valid JSON (`0` premature `DONE`).

**Summary of Pre-Registered `12f` Verdicts (full 8-section breakdown in [OMM_REPORT.md §8](OMM_REPORT.md#8-experiment-12f_v1_1_fixes-v11-closure--8-section-audit)):**
- **Dev Calibration & Mixed `M=16` ([`eval_12f_v5_dev_cal.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_dev_cal.json), `596a033` / `a96effa`):** `M=16` **PASS** (`97.27%` fire+T1, `85.57%` del, `100%` chat, `99.5%` prose; mixed seen/unseen `98.16%` Top-1); `M=80` **FAIL** (`50.92%` del `< 70%`).
- **Full Audit M1/M3/M4 + Sec 2/3/5 ([`eval_12f_v5_full_audit.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_full_audit.json), `270b8c7` / `80ce142`):** **5/5 PASS** (`92.33%` M4 joint, `99.0%` strict tool JSON / `98.0%` exact keys / `0.0 pp` oracle-ladder drop, `90.00%` neutral M3, `17/18` suffix-cue 2×2, `12/12` swap & paraphrase).
- **Sec 4/6/8 Closure ([`eval_12f_v5_sec468_closure.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_sec468_closure.json), `8f46ed7` / `bcca555` / `dc97ab6`):** **1/3 PASS** — Sec 6 Turn-2 KV 4-arm **PASS** (`gap_replay` `1.11%` empty / `0%` bleed, `compact_replay` `1.67%` / `0%`, vs. `live_mask` `11.11%` / `0.56%` and `resident` `18.89%` / `1.11%`); Sec 4 NULL gating **FAIL** (`G2` Uniform `M=80` `del = 74.42% < 75%`, `M=16` `pos = 90.54% < 92%`; `~0.83` AUROC plateau); Sec 8 unmerged latency **FAIL** (`9.49` schema tok PASS, `211.86 ms` warm dec+hyd `> 100 ms`).
- **Merged `ctx-LoRA` Parity & Eager Latency ([`eval_12f_v5_merged_ctx_latency.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_merged_ctx_latency.json), `586f4a3` / `0fbbadc` / `4657076`):** **0/2 PASS** — Gate 1 **FAIL** (`Stage 3 q_t cos = 0.999446 < 0.9999`, `max |ds| = 0.2078 > 0.05` from BF16 rounding, with `32/32` agreement and `+0.00 pp` quality drift across 400 turns); Gate 2 **FAIL** (`93.13 ms` `M=16` dec+hyd, `42.66 ms/tok`, `967.72 ms` E2E, `995.4 MiB` serving-only peak VRAM — `2.28×–2.41×` faster than unmerged, bounded by a `~43 ms/pass` eager PyTorch kernel-launch floor).
- **Level 2 Zero-Text Embedded Menus ([`eval_12f_v6_level2.json`](experiments/12f_v1_1_fixes/results/eval_12f_v6_level2.json), `2540da3` / `a1c18fc`):** **3/4 PASS** (Gate 1 M1, Gate 2 M3 `95.17%` + `18/18` suffix-cue, Gate 4 `12/12` swap & paraphrase PASS; Gate 3 M4 `86.33%` **FAIL** on `steer_cued = 82%` and arm-a `valid/recall/F1` from Level-1 `dev` threshold abstentions).

**Scope & Known Limitations (`v1.1`):** All `12f` runs are single-seed on `Qwen/Qwen2.5-0.5B` (no 3-seed or `SmolLM3-3B` `12f` replication yet); evaluations cover single-turn dispatch only (no multi-turn tool-return loops or training-time Turn-2 KV hygiene), flat schemas without strict value/type/executor grading, no compositional multi-axis steering (`0%` in `12a`), and pure eager PyTorch latency only (no CUDA graphs, `torch.compile`, or C++ runtime). See [OMM_REPORT.md §9](OMM_REPORT.md#9-scope--known-limitations-v11-status).

---

## Baseline Results (`omm-v1.0`, commit `a7d6ff3`)

All values below are read directly from the tracked JSON outputs in `experiments/12a_unified_loop/runs/` and `experiments/12e_hardening/runs/`. Multi-seed standard deviations use sample standard deviation (`ddof=1`).

| Experiment / Check | Backbone & Scale | Measured Outcomes | Pre-Registered Verdict |
|---|---|---|---|
| **H4: 3-Seed Reproducibility** ([`h4_multiseed_12a.json`](experiments/12e_hardening/runs/h4_multiseed_12a.json)) | `Qwen2.5-0.5B` (`494M`, `16.8M` trainable, seeds `0, 1337, 2027`) | **LM metrics vs. `P1_multi`:** WT103 NLL ratio `0.9986×` (`2.7714 ± 0.0008`), TinyStories ratio `0.9924×` (`1.5994 ± 0.0009`), `E[Σp] = 0.9925`. **M2 unseen tools (94 held-out):** 16-way Top-1 `91.6% ± 2.5%` (AUROC `0.9891`), Prose NULL AUROC `0.9920`, Deleted-Tool NULL AUROC `0.8732`, valid JSON `95.0%` (`3/3`), max menu-order diff `0.0`. **M3 silent steering (600 rollouts/seed):** diagonal `95.8% ± 1.8%`, off-diagonal `0.39%`, max control `1.22%`, post-`R_in` `E[Σp] = 0.9812`. | **PASS (4/4)** (`M3 min ≥ 90.0%`, `M2 min ≥ 88.0%`, `std ≤ 3.0 pp`, LM ratio `≤ 1.01×` & order diff `0` met on all 3 seeds) |
| **H2: Prompted Baselines & Efficiency** ([`h2_prompted_baseline.json`](experiments/12e_hardening/runs/h2_prompted_baseline.json)) | `Qwen2.5-0.5B-Instruct` (`P-Zero`, `P-LoRA`) vs. `OMM 12a` | **Prompt & batch-1 latency:** `0.0` menu prompt tokens vs. `402.6` (`P-LoRA`, `-100.0%`) and `445.6` (`P-Zero`); `55.2` vs. `457.8` total prompt tokens (`-87.94%`); mean decision latency `73.8 ms (cached menu)` vs. `348.6 ms` (`P-LoRA`, `4.72×` faster; `136.4 ms` including cold 16-tool encoding); `0` truncated prompts. **Task comparison:** M2 unseen ranking `92.6%` (`OMM`) vs. `81.9%` (`P-LoRA`) / `21.6%` (`P-Zero`); M2 valid JSON `95.0%` vs. `83.0%` / `12.5%`; M3 diagonal `97.2%` vs. `92.7%` / `41.0%`; M2 Deleted-Tool NULL accuracy `79.8%` raw / `67.2%` H1 (`OMM`, AUROC `0.8539`) vs. `67.4%` (`P-LoRA`, AUROC `0.8683`) and `81.7%` (`P-Zero`, step-0 AUROC `0.5002`, positive-query abstain rate `76.0%`); M4 joint success `69.3%` raw / `70.7%` H1 (`OMM`) vs. `81.0%` (`P-LoRA`) / `28.7%` (`P-Zero`). | **FAIL** (failed pre-registered gate `OMM Deleted-Tool NULL accuracy > P-Zero`: `79.8%` raw and `67.2%` H1 `< 81.7%`; all other 7 sub-gates passed) |
| **H3: 6.2× Scale & 2nd Model Family** ([`h3_scale_backbone2.json`](experiments/12e_hardening/runs/h3_scale_backbone2.json)) | `SmolLM3-3B-Base` (`3.08B`, `64.0M` trainable, GQA+NoPE, seed `0`) | **H3a (`P1_multi`):** WT103 NLL `2.2885` (`0.878×` P0), `E[Σp] = 0.9915`, Uniform drift `0.40 pp`, Hard-Ban AUROC `0.9854`. **H3b M1–M3:** M2 unseen 16-way Top-1 `85.7%` (AUROC `0.9838`), Prose NULL AUROC `0.9975`, Deleted-Tool NULL AUROC `0.8586`, valid JSON `99.5%`, param-key hit `77.9%`; M3 steering diagonal `99.0%` (`5/6` modes at `100%`), off-diagonal `0.0%`, all 3 causality controls `0.0%`, post-`R_in` `E[Σp] = 0.9982`. **H3b M4:** `68.3%` raw / `68.0%` H1 dev-calibrated. | **H3a PASS; H3b 3/4 PASS** (M1, M2, M3 passed; M4 failed `< 70%` threshold) |
| **M4: Autonomous Closed Loop** ([`h1_calibration.json`](experiments/12e_hardening/runs/h1_calibration.json), [`h3_scale_backbone2.json`](experiments/12e_hardening/runs/h3_scale_backbone2.json), [`h4_multiseed_12a.json`](experiments/12e_hardening/runs/h4_multiseed_12a.json)) | `Qwen2.5-0.5B` (3 seeds) & `SmolLM3-3B` (seed `0`) | End-to-end Select → Re-Inject → Generate across 300 mixed turns (zero teacher forcing): `66.3% ± 3.2%` raw (`66.7% ± 3.8%` H1 best; seed 0 `69.3%` raw / `70.7%` H1 VarA) on 0.5B; `68.3%` raw (`68.0%` H1) on 3B; `81.0%` for `P-LoRA`. Breakdowns logged a `-3.20` logit seen-vs-unseen tool shift (`H1`) and lower cued-steering joint success than routing accuracy (`97%` route → `58%` joint on 3B; `97%` → `45%` on 0.5B seed `2027`). | **FAIL** (`< 75%` gate on 0.5B; `< 70%` gate on 3B; see [OMM_REPORT.md §7](OMM_REPORT.md#7-v10-limitations--open-problems-0912e) & [§8](OMM_REPORT.md#8-experiment-12f_v1_1_fixes-v11-closure--8-section-audit)) |

> **v1.0 post-hoc eval-only diagnostics** ([`posthoc_diagnostics.json`](experiments/12e_hardening/runs/posthoc_diagnostics.json), non-preregistered): at `M = 94` unseen tools, observed Top-1 was `83.4%` (0.5B) and `69.4%` (3B) with rank AUROC `> 0.99`, while Deleted-Tool AUROC was higher under `1 - max p` and `Π(1 - p)` than under `clip(1 - Σp)`; on multi-turn continuations, leaving `R_in` in Turn 1's KV cache yielded `+0.33 pp` (0.5B) and `-2.67 pp` (3B) Turn-2 mode-fire delta relative to recomputed `R_in`-omitted prefixes (suffix replay), alongside `+18.33 pp` (0.5B) and `+22.67 pp` (3B) premature-`<EOS>` empty Turn-2 responses (`0.0%` / `1.0%` when `T1_gen` was recomputed without `R_in`; see the `12f` 4-arm KV comparison separating zero-recompute `live_mask` from suffix replay in [OMM_REPORT.md §8.3.6](OMM_REPORT.md#836-turn-2-kv-cache-lifetime-sec-6)).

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

Commands to retrain `12a_unified_loop`, run `12e_hardening` Checks H1–H4 + post-hoc diagnostics, and reproduce `12f_v1_1_fixes` (`v5_fork2` & `v6_level2`) from scratch on a single 10 GiB+ CUDA GPU (recorded hardware/software in [ENV.md](ENV.md)):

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

# 5. Run v1.1 (12f_v1_1_fixes: schema-aligned splits, v5_fork2 & v6_level2, clean git tree required)
.venv/bin/python experiments/12f_v1_1_fixes/prep_aligned_data.py
.venv/bin/python experiments/12f_v1_1_fixes/train_12f_fork2.py --name unified_12f_v5_fork2 --steps 3000 --seed 0
.venv/bin/python experiments/12f_v1_1_fixes/eval_12f_v5_dev_cal.py
.venv/bin/python experiments/12f_v1_1_fixes/eval_12f_v5_full_audit.py
.venv/bin/python experiments/12f_v1_1_fixes/eval_12f_v5_sec468_closure.py
.venv/bin/python experiments/12f_v1_1_fixes/eval_12f_v5_merged_ctx_latency.py
.venv/bin/python experiments/12f_v1_1_fixes/train_12f_v6_level2.py --name unified_12f_v6_level2 --steps 3000 --seed 0
.venv/bin/python experiments/12f_v1_1_fixes/eval_12f_v6_level2.py
```

---

## Earlier Archives (`00`–`08`, `SPEED_WALL.md`)

Prior work in this repository — `experiments/00_menu_oracle` through `experiments/08_parallel_dsl` and the inference-throughput notes in [SPEED_WALL.md](SPEED_WALL.md) — remains unmodified alongside the complete [LOG.md](LOG.md) to preserve git history and commit SHAs. The Open-Menu Model series starts at [`experiments/09_disjoint_menu`](experiments/09_disjoint_menu).
