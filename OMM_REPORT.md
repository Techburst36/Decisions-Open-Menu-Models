# Open-Menu Model (OMM) — Experimental Report (09–12f)

> The documentation, tables, and experimental summaries below this line were organized and written by an AI from the repository's raw experiment logs and JSON outputs.

**Repository:** `Techburst36/Decisions-Open-Menu-Models` · **v1.0 Release Anchor:** `a7d6ff3` (`2026-11-28`) · **v1.1 Closure Commits (`12f-v1.1-fixes`):** `596a033` / `a96effa` through `2540da3` / `a1c18fc` (`2026-11-30` – `2026-12-01`) · **Scope:** Experiments `09_disjoint_menu` through `12f_v1_1_fixes`

---

## Summary of Recorded Findings

This report summarizes experiments `09_disjoint_menu` through `12f_v1_1_fixes`, spanning 5.3M-parameter scratch transformers on TinyStories, **Qwen2.5-0.5B** (`494M`, 3 Stage-2 seeds in `12e H4`, single-seed `v1.1` runs in `12f`), and **SmolLM3-3B-Base** (`3.08B`, 6.22× parameter scale, GQA+NoPE, `12e H3`).

### v1.0 Recorded Outcomes (`09`–`12e`, Anchor `a7d6ff3`)

**Pre-registered outcomes that met their thresholds (`09`–`12e`):**
- **Stage-1 `S2` sigmoid conversion (`12c`, `12a P1_multi`, `H3a`):** Replacing softmax with independent sigmoids over frozen `W_vocab` and a ridge-initialized linear context bias `b(q_t)` recorded `2.7243 ± 0.0012` WT103 NLL vs. `2.7093` for matched Softmax LoRA (`1.0055×`, `+0.0150` nats, 3 seeds), lower OOD NLL than Softmax LoRA (`0.958×` TinyStories, `0.990×` HellaSwag+ARC), `E[Σ_v p_v]` in `[0.99, 1.00]`, Uniform variable-`K` drift `0.40–0.60 pp`, and Hard-Ban `NULL` AUROC `0.985–0.996`.
- **Prompt overhead & batch-1 decision latency (`H2`):** On 16-tool menus, `OMM 12a` used `0.0` menu prompt tokens vs. `402.6` for `P-LoRA` (`-100.0%`) and `55.2` vs. `457.8` total prompt tokens (`-87.94%`), with `73.8 ms (cached menu)` mean batch-1 decision latency vs. `348.6 ms` for `P-LoRA` (`4.72×` faster; `136.4 ms` cold 16-tool encode).
- **Unseen-tool selection (`12a`, `H3b`, `H4`):** Across 94 held-out Glaive tools with exact `0.0` menu-order difference, 16-way unseen Top-1 was `91.6% ± 2.5%` on Qwen2.5-0.5B (3 seeds, AUROC `0.9891`, Prose NULL AUROC `0.9920`, Deleted-Tool NULL AUROC `0.8732`, valid JSON `95.0%`) and `85.7%` on SmolLM3-3B (`99.5%` valid JSON, `77.9%` param-key hit).
- **Silent behavioral steering (`12a`, `H3b`, `H4`):** With `0` text steering cues and unseen mode descriptions across 6 modes (600 rollouts/seed), diagonal verifier pass rate was `95.8% ± 1.8%` on Qwen2.5-0.5B (3 seeds, `0.39%` off-diagonal, max control `1.22%`, post-`R_in` `E[Σp] = 0.9812`) and `99.0%` on SmolLM3-3B (`5/6` modes at `100%`, `0.0%` off-diagonal, `0.0%` across all 3 causality controls, post-`R_in` `E[Σp] = 0.9982`).

**Pre-registered outcomes that did not meet their thresholds (`09`–`12e`):**
- **End-to-end autonomous execution (`M4` in `12a`, `H1`, `H3b`, `H4`):** Autonomous Select → Re-Inject → Generate across 300 mixed turns recorded `66.3% ± 3.2%` raw (`66.7% ± 3.8%` H1 best; seed 0 `69.3%` raw / `70.7%` H1 VarA, threshold `≥ 75%`) on Qwen2.5-0.5B and `68.3%` raw / `68.0%` H1 (threshold `≥ 70%`) on SmolLM3-3B, lower than `P-LoRA` (`81.0%`). Logged breakdowns show a `-3.20` logit seen-vs-unseen tool shift (`H1`) and lower cued-steering joint success than routing accuracy (`97%` routing vs. `58%` joint on 3B; `97%` vs. `45%` on 0.5B seed `2027`).
- **`H2` Deleted-Tool `NULL` gate:** Failed the pre-registered criterion `OMM Deleted-Tool NULL accuracy > P-Zero` (`79.8%` raw and `67.2%` H1 `< 81.7%` for `P-Zero`; logged `P-Zero` positive-query abstain rate was `76.0%` and step-0 Deleted-Tool AUROC was `0.5002` vs. OMM `0.8539`).
- **Post-hoc eval-only diagnostics (non-preregistered):** Scaling unseen tool menus from `M = 16` to `M = 94` recorded `83.4%` (0.5B) and `69.4%` (3B) Top-1, `Σp > 1` on `17.6%–24.9%` of positive queries, and higher Deleted-Tool AUROC under `1 - max p` and `Π(1 - p)` than `clip(1 - Σp)`. In Turn-2 continuations, leaving `R_in` in Turn 1's KV cache recorded `+0.33 pp` (0.5B) and `-2.67 pp` (3B) Turn-2 mode-fire delta vs. recomputed `R_in`-omitted prefixes, alongside `+18.33 pp` (0.5B) and `+22.67 pp` (3B) empty Turn-2 (`<EOS>`) rates (`0.0%` and `1.0%` under full prefix recomputation without `R_in`).

### v1.1 Recorded Outcomes (`12f_v1_1_fixes` on `Qwen2.5-0.5B`, Seed `0`, Commits `596a033`–`a1c18fc`)

All `12f` runs below were evaluated on `glaive_splits_aligned.json` (`100.0%` $T \subseteq C$, versioned interfaces, family-disjoint menus) with a clean-git assertion and `dev`-only threshold fitting (see §8 for full breakdowns and split-boundary footnotes).

**Pre-registered outcomes that met their thresholds (`12f`):**
- **`v5_fork2` dev calibration (`596a033` / `a96effa`, M=16 gate PASS):** Frozen `dev` scalar `tau_logit* = -4.40` achieved `97.27%` `pos_fire_and_top1`, `85.57%` `del_tool_null`, `100.0%` `notool_chat_null`, and `99.50%` `prose_null` on `test` `M=16` (`98.16%` Top-1 / `96.23%` fire+top1 on mixed 50% seen / 50% unseen `M=16`).
- **`v5_fork2` full M1/M3/M4 + Sec 2/3/5 audit (`270b8c7` / `80ce142`, 5/5 gates PASS):** M1 (`WT103` `2.7730` [`0.9992× P1`], `TinyStories` `1.6028` [`0.9945× P1`], Uniform drift `0.50 pp`, Hard-Ban AUROC `0.9829` / `0.9956`), M3 6×6 neutral steering (`90.00%` diag at the `≥ 90.0%` boundary, `0.73%` off-diag, max control `1.33%`), Sec 5 suffix-cue 2×2 (`6/6` `NUMBERED_STEPS`, `17/18` total vs. `2/18` suffix-only), M4 autonomous loop (`92.33%` joint on `n=300`, `99.0%` strict no-dup JSON + $T \subseteq C$ / `98.0%` exact key match / `99.48%` micro F1 on `100` unseen tools with `0.0 pp` oracle-ladder drop, `83.0%` `null_all`, `95.0%` `steer_cued`, `order_diff = 0.0`), and Sec 2 paraphrase vs. key-swap (`12/12` `A/B` swap, `+1.6814` nats/tok, `12/12` `A/A'` exact match).
- **`v5_fork2` Turn-2 KV-cache 4-arm comparison (`8f46ed7` / `bcca555` / `dc97ab6`, Sec 6 PASS):** On `n=180` fixed-`T1_gen` episodes, both `gap_replay` (`1.11%` empty, `0.00%` bleed) and `compact_replay` (`1.67%` empty, `0.00%` bleed) cleared the `≤ 2.0%` gate; zero-recompute `live_mask` reduced empty-`<EOS>` from `18.89%` (`resident`) to `11.11%` (`0.18 ms`) but did not clear the diagnostic `≤ 5.0%` line.
- **`v6_level2` zero-text embedded parameter menu (`2540da3` / `a1c18fc`, 3/4 gates PASS):** Passed Gate 1 M1 (`WT103` `2.7735`, `TinyStories` `1.6034`), Gate 2 M3 + Sec 5 (`95.17%` neutral 6×6 diag, `0.10%` off-diag, `18/18` suffix-cue 2×2), and Gate 4 Sec 2 (`12/12` `A/B` swap, `12/12` `A/A'` exact text match with `0.0` prompt schema tokens). On fired unseen-tool oracle arms (b)/(c), Level 2 recorded `98.0%` valid JSON, `100.0%` $T \subseteq C$ on valid JSON, `98.0%` exact key match, `96.9%` recall, and `98.4%` F1 (`0` premature-`DONE` errors).

**Pre-registered outcomes that did not meet their thresholds (`12f`):**
- **`v5_fork2` M=80 static calibration (`a96effa`, M=80 FAIL):** Static `tau_logit* = -4.40` recorded `50.92%` `del_tool_null` at `M=80` (`< 70.0%`).
- **`v5_fork2` Sec 4 menu-size/margin NULL gating (`dc97ab6`, Sec 4 FAIL):** Neither dev-fit `G1` nor `G2` cleared all three joint criteria (`G2` Uniform `M=80` `del = 74.42%` vs. `≥ 75.0%`; Uniform `M=16` `pos = 90.54%` vs. `≥ 92.0%`; both beat `G0` on Adversarial `M=16`). Uniform `M=80` and Adversarial `M=16` shared an empirical `~0.83` AUROC plateau.
- **`v5_fork2` Sec 8 unmerged Batch-1 latency (`dc97ab6`, Sec 8 FAIL):** Fork 2 schema hydration passed token overhead (`9.49` tokens, `-97.64%` vs. `P-LoRA` `402.58`), while unmerged eager `DualLoRALinear` warm decision+hydration took `211.86 ms` at `M=16` (`> 100.0 ms`).
- **`v5_fork2` FP32-then-BF16 `ctx-LoRA` merge parity & eager latency (`586f4a3` / `0fbbadc` / `4657076`, 0/2 gates PASS):** Gate 1 missed two strict BF16 numerical lines (`Stage 3 q_t cos = 0.999446 < 0.9999`, `M=16 max |ds| = 0.2078 > 0.05`) despite `32/32` Top-1/first-token agreement and exact `+0.00 pp` quality drift across `400` turns (`M=16` & `M=80`). Gate 2 cut warm decision+hydration `2.28×` to `93.13 ms` (`M=16`, clearing the earlier `≤ 100 ms` line) and decode `2.41×` to `42.66 ms/tok` (`967.72 ms` warm E2E), missing the stricter `≤ 60.0 ms` / `≤ 25.0 ms/tok` / `≤ 600.0 ms` lines due to a flat `~43 ms/pass` eager PyTorch kernel-launch floor.
- **`v6_level2` Gate 3 M4 autonomous loop (`a1c18fc`, Gate 3 FAIL):** Recorded `86.33%` overall joint (`≥ 85.0%` PASS), `91.0%` `tool_pos` (`≥ 90.0%` PASS), `86.0%` `null_all` (`≥ 80.0%` PASS), and `100.0%` $T \subseteq C$ on valid JSON (`L1/L2 order_diff = 0.0`), but failed `steer_cued` (`82.0% < 90.0%`, `15/17` `NUMBERED_STEPS` unseen-cue abstentions under dev midpoint `tau_steer* = -0.30`) and arm (a) `valid_json` (`91.0% < 97%`), `recall` (`91.15% < 95%`), and `F1` (`95.37% < 96%`) due to `7/100` Level-1 `tau_tool* = -3.80` abstentions. Per the pre-registered v1.1 selection rule (`2540da3`), **`unified_12f_v5_fork2` is retained as the sole v1.1 headline checkpoint**.

---

## 1. Problem Formulation & Architecture (`S2`, `B1`, `R_in`, Native `NULL`)

### 1.1 Context of the Evaluation
In a standard closed-vocabulary softmax LM, exposing a runtime menu `M_t = {m_1, ..., m_K}` requires serializing options into the text prompt. In the `H2` benchmark on 16-tool menus, prompt serialization added `402.6` menu tokens (`P-LoRA`) or `445.6` menu tokens (`P-Zero`) per turn, resulted in `348.6 ms` mean batch-1 decision latency (`P-LoRA`), and produced `33.1%` non-conforming format outputs under zero-shot prompting (`P-Zero`). Earlier experiments (`10_null_and_scale`, `12c_hardening`) also measured how softmax normalization behaves when the correct option is absent (`NULL`): explicit softmax `e_null` arms (`S0`, `S1`) dropped `-25 pp` on Hard `K = 1024` menus, and joint vocabulary-plus-menu softmax (`C1`) put `0.9990` dynamic mass on spans even on all-decoy menus (`0.4945` Case A/C AUROC).

### 1.2 Components Evaluated in `12a` and `H3b`

```
                    +-----------------------+
  User context c -> | Frozen Base + ctx-LoRA | -> hidden q_t
                    +-----------+-----------+
                                |
          +---------------------+---------------------+
          |                                           |
          v  (Static Vocab V: S2)                     v  (Dynamic Menu M_t: B1)
  p_v = σ(w_v^T q_t + b(q_t))                 e_m = OptEnc(desc_m)  [top 6 layers opt-LoRA,
  b(q_t) = w_b^T q_t + b_0                                            lower layers + W_vocab frozen]
  E[Σ_v p_v] ≈ 1.0                            p_m = σ(e_m^T q_t + b_opt)
                                              P(NULL) = clip(1 - Σ_{m∈M} p_m, 0, 1)
                                                         |
                                      if P(NULL) < τ*: pick m* = argmax p_m
                                                         |
                                                         v  (Continuous Re-Injection)
                                              v_in = R_in(e_{m*})  [RMS matched to embed_tokens]
                                              append single slot v_in -> decode response via S2/LM
```

1. **`S2` Independent Sigmoids & Native `NULL`:**  
   Every token `v ∈ V` is scored independently as `p_v = σ(w_v^T q_t + b(q_t))`, with `W_vocab` frozen and `b(q_t) = w_b^T q_t + b_0` (`d + 1` parameters). Before step 0, `(w_b, b_0)` is fit via float64 ridge regression on `8,192` frozen hidden states to target `-logsumexp(W_vocab q_t)` (recorded `R² = 0.852` on Qwen2.5-0.5B; `R² = 0.984` on SmolLM3-3B). Training `ctx`-LoRA + `b_head` with chunked summed BCE drives `E[Σ_v p_v] ≈ 1.0`. For any runtime subset `M_t`, three `P(NULL)` estimators were evaluated:
   - Sum estimator (used in `10`–`12e`): `P_sum(NULL) = clip(1 - Σ_{m ∈ M_t} p_m, 0, 1)`
   - Product estimator (evaluated in `10`, `11b`, post-hoc): `P_prod(NULL) = Π_{m ∈ M_t} (1 - p_m)`
   - Max estimator (evaluated in `10`, post-hoc): `P_max(NULL) = 1 - max_{m ∈ M_t} p_m`

2. **`B1` Frozen-Trunk Option-LoRA Encoder:**  
   Option strings are encoded independently through frozen lower layers (`0..17` on Qwen2.5-0.5B; `0..29` on SmolLM3-3B) and a disjoint Option-LoRA (`opt`-LoRA, `r=8`) on the top 6 layers (`18..23` or `30..35`), followed by `BidirectionalOptionHead` (normalized using frozen hidden-state buffers `h_mean`, `h_std`) and `SingleVecOptionHead` producing `e_m ∈ R^d`. Independent per-option encoding yielded `0.0` measured menu-order difference across all evaluations.

3. **Continuous Re-Injection Adapter (`R_in`):**  
   When option `m*` is selected, `ContinuousReinjectionAdapter` maps `e_{m*}` to one continuous embedding slot `v_in = R_in(e_{m*}) ∈ R^d`, initialized to match the base model's `embed_tokens` RMS (`step0 rin_rms_ratio = 1.0000`), and appends `v_in` directly to the input sequence prior to decoding (`0` text tokens added).

4. **Two-Stage Training Protocol:**  
   - **Stage 1 (`P1_multi` / `H3a`, 2,000 steps):** Balanced 4-domain `S2` training (WikiText-103, TinyStories train, `the-stack-smol-xl` code, `GSM8K + SciQ`).
   - **Stage 2 (`12a` / `H3b`, 3,000 steps):** Warm-started from Stage 1, optimizing 5 microbatched losses (`L_tok_s2`, `L_tool_menu`, `L_steer_menu`, `L_tool_reinj`, `L_steer_reinj`), with step-0 checks verifying `0.0` gradient from option encoding into `W_vocab`, frozen lower layers, and `ctx`-LoRA.

| Backbone | Base Params | Layers (`opt_split`) | `d` / `V` | Pos Emb / Attn | Trainable Params (`ctx` / `opt` / `head+R_in`) | Peak VRAM (Stage 2) |
|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B` (`12a`) | `494.03M` | `24` (`18`) | `896` / `151,936` | RoPE / GQA | `16.80M` (`3.40%`: `8.80M` / `1.10M` / `6.90M`) | `4,237 MiB` |
| `HuggingFaceTB/SmolLM3-3B-Base` (`H3b`) | `3,075.10M` (`6.22×`) | `36` (`30`) | `2048` / `128,256` | NoPE + RoPE / GQA | `63.99M` (`2.08%`: `30.23M` / `2.52M` / `31.25M`) | `7,469 MiB` |

---

## 2. Chronological Experimental Arc (`09` → `12e`)

1. **`09_disjoint_menu` → `09b` → `09c` (5.59–5.72M Scratch Models on TinyStories):**  
   `09` tested disjoint gloss-defined dynamic menus on a 5.59M model. It passed 3/4 pre-registered metrics: M1 `V_base` loss `0.9915×` Arm A (threshold `≤ 1.02×`, false fire `0.95% < 1%`), M3 zero-shot Top-1 `35.10%` (threshold `≥ 30%`; permuted-gloss control `6.1% / 7.0%`), and M4 post-seen NLL `0.9669×` Arm A (`≤ 1.05×`). It failed M2 seen Top-1 at `68.49%` (threshold `≥ 70%`, gap `-1.51 pp`), and descriptive probes recorded zero-shot verb fire `0.26%` and post-ZS NLL `2.3176`. `09b` (2×2 factorial of order-aware encoding and stochastic bridge) and `09c` (`B4` embedding alignment) failed all 3 fix criteria (`0/3`): `B3` raised zero-shot verb fire to `17.06%` and lowered post-ZS NLL to `2.0883` but exceeded the `< 1%` false-fire guardrail (`1.74%`); `B4` passed guardrails (`0.93%` false fire) with `0.999` train-300 cosine vs. `0.445` ZS-50 cosine and `26.44%` ZS Top-1.

2. **`10_null_and_scale` (5.32M Scratch, `S0` vs. `S1` vs. `S2`, `K = 2..1024`):**  
   Compared softmax + `e_null` (`S0`), softmax + `log(|M|)` (`S1`), and independent sigmoids (`S2`) across `K ∈ {2, 8, 32, 128, 1024}`. All three arms passed M1, M2, and M4, and all three arms failed the pre-registered M3 frozen-`τ*` scale-invariance criterion (Uniform drift `13.12 / 13.43 / 11.99 pp > 10 pp`; Hard min-BA `58.5% / 59.1% / 57.8% < 70%`, with `S2` dev-tuned `τ* = 0.9654`). Across arms, `S2` recorded the lowest all-token NLL (`1.6019` vs. `1.6010` Arm A = `1.0005×`, `E[Σp] = 0.9986`), highest M4 Hard-Ban AUROC (`0.9941`, `ΔP(NULL) = +0.7618` vs. `+0.3777` `S0` / `+0.4152` `S1`), and lowest natural-threshold (`> 0.5`) drift (`1.88 pp` Uniform [`74.4%–76.3%`], `4.05 pp` Hard [`74.6%–78.7%`], compared with `7.47 / 9.46 pp` Uniform and `24.52 / 25.39 pp` Hard natural-argmax drift for `S0` / `S1`).

3. **`11a_mixed_granularity` & `11b_pretrained_s2` (Multi-Token Spans & `Qwen2.5-0.5B`):**  
   `11a` evaluated isolated (`M0`) vs. unified (`M1`) `S2` over mixed tokens and multi-token spans on 5.72M scratch models. `M1` passed M1 (`1.5945` NLL, `0.9954×` S2) and M2 (`65.51%` Top-1, `0.9514` AUROC, tail L4/L8 `0.895 / 0.910`, unseen `{3,6,12}` `58.0%`), and failed M3 (Case A valid pick `62.0% < 75%`, Case B corrupt-8 reject `98.2%`, Case C NULL `85.5%`) and M4 (store walk `1.063 tok/step`, `675 err/1k`, judge PPL `8.75`).  
   `11b` applied `S2` conversion to `Qwen2.5-0.5B` (`V = 151,936`). `P1` passed M1 (`2.7257` norm NLL, `0.887×` frozen `P0`, `E[Σp] = 0.9976`) and failed M2 (`Uniform` drift `0.57 pp`, Hard-Ban AUROC `0.9867` / `+0.739`, but `min_bal_acc = 64.9% < 70%` threshold). `P2` added self-encoded spans with `+0.0002` nats WT103 NLL change (`2.7259`), passed M1, and failed M2, M3 (`37.35%` train Top-1, `L=24` `47.8%`), and M4 (HellaSwag `29.0%`, ARC-Easy `38.6%`, `-11.4 pp` blind drop).

4. **`12c_hardening` (3-Seed `P1`, OOD Audit, and DVAGEN `C1` Comparison on `Qwen2.5-0.5B`):**  
   Passed M1 and M2 (`3/3` seeds): across 3 seeds (`0, 101, 202`), `P1` recorded `2.7243 ± 0.0012` WT103 norm NLL vs. `2.7093` for matched Softmax LoRA `C0` (`1.0055×`, `+0.0150` nats), `E[Σp] = 0.9983 ± 0.0006`, Uniform drift `0.60 ± 0.10 pp`, and Hard-Ban AUROC `0.9868 ± 0.0001`. Failed M3 on OOD Hard-Ban: `P1` recorded lower NLL than `C0` on both OOD corpora (`2.7795` vs. `2.9002` TinyStories [`0.958×`]; `3.0926` vs. `3.1228` HS+ARC [`0.990×`]) and `E[Σp] = 1.0158 / 0.9206`, while OOD Hard-Ban AUROC was `0.9169 / 0.9379` (`< 0.95`) and `ΔP(NULL)` was `+0.4660 / +0.5511` (`< +0.60`). Failed M4's strict static LM-tax inequality (`P2 - P1 = +0.00017` nats vs. `C1 - C0 = +0.00004` nats). In the logged span and MC measurements, `C1` had `99.91%` span-fire rate (`0.9990` mean joint dynamic mass), `0.4945` Case A/C NULL AUROC, `0.25%` Case A valid picks at dev `τ* = 0.98`, and `0.460` HellaSwag NULL AUROC; in-menu unseen span joint AUC for `C1` vs. `P2` was `0.8931` vs. `0.8473` across `{3, 6, 12, 24}` and `0.9208` vs. `0.8704` at `L=24`.

5. **`12b_biencoder_ceiling` (`B1` Option-LoRA vs. `B2` Late Interaction on `Qwen2.5-0.5B`):**  
   Both `B1` and `B2` passed M1 (`2.7199` NLL, `0.9979×` P1, Hard-Ban `0.988`) and failed M2 and M3 (`B1` train Top-1 `48.66%`, unseen `L=24` `62.15%`, tail mean `0.8319`, HellaSwag `33.6%`, ARC `34.0%`). On the pre-registered M4 decision gate (`B2` required to exceed `B1`), `B2` measured `-0.23 pp` on tail AUROC (`0.8296` vs. `0.8319`) and `-0.20 pp` on HellaSwag (`33.4%` vs. `33.6%`), selecting `B1` for `12a`.

6. **`12a_unified_loop` (`P1_multi` + `B1` + `R_in` on `Qwen2.5-0.5B`, seed `0`):**  
   Stage 1 (`P1_multi`) passed its OOD audit (`TS` norm NLL `1.6117`, `-1.168` nats vs. `12c` `P1`; Hard-Ban AUROC `0.9816` WT103, `0.9961` TS, `0.9553` OOD-2). Stage 2 passed 1/4 strict pre-registered gates:
   - **M1 (FAIL):** WT103 `0.9986×` and TS `0.9918×` passed; OOD-2 NLL ratio `1.0219×` exceeded the `≤ 1.02×` threshold (`+0.0019×`).
   - **M2 (FAIL):** Unseen 16-way Top-1 `92.6%`, AUROC `0.9878`, Prose NULL `0.9888`, Deleted-Tool NULL `0.8539`, valid JSON `95.0%`, and `drop_vs_zero = 1.359` nats passed; `drop_vs_wrong = 0.059` nats failed the `≥ 0.15` nats threshold.
   - **M3 (PASS):** Silent steering diagonal `97.2%` (`min 92%`), off-diagonal `0.23%`, controls `0.17% / 1.33% / 1.33%`, post-`R_in` `E[Σp] = 0.9838`. Descriptive compositional stretch recorded `0.0%` joint on both pairs.
   - **M4 (FAIL):** Autonomous route accuracy `78.7%`, overall joint success `69.3%` (`< 75%` threshold).

7. **`12e_hardening` (Checks `H1`–`H4`):**  
   - **H1 (Calibration Audit — FAIL):** Measured mean `true_logit` on positive tool queries at `+2.03` (seen train) vs. `-1.16` (unseen test), a `-3.20` logit shift (`mean P(NULL)` `10.7%` seen vs. `60.2%` unseen). Dev-calibrated Variant A (`Δb_tool = +0.2, τ = 0.95`) reached `70.67%` M4 joint success (`+1.33 pp` over raw `69.33%`, `null_del = 58%`); Variant B (`τ_tool = 0.77, τ_steer = 0.91`) reached `66.67%` (`null_del = 82%`). Both fell below the `75%` gate.
   - **H2 (Prompted Baselines — FAIL):** Compared `OMM 12a` against `Qwen2.5-0.5B-Instruct` zero-shot (`P-Zero`) and LoRA fine-tuned (`P-LoRA`, `8.80M` params, 3,000 steps, `0` truncated prompts at `max_seq_len=1024`). Passed 7/9 sub-checks: menu prompt tokens `-100.0%` (`0.0` vs. `402.6`), total prompt tokens `-87.94%` (`55.2` vs. `457.8`), batch-1 decision latency `4.72×` faster than `P-LoRA` (`73.8 ms (cached menu)` vs. `348.6 ms`), and higher M2 unseen Top-1 than `P-Zero` (`92.6%` ranking / `66.7%` raw gated / `79.1%` H1 gated vs. `21.6%`). Failed the 2 Deleted-Tool NULL sub-checks vs. `P-Zero` (`79.8%` raw and `67.2%` H1 vs. `P-Zero` `81.7%`; logged `P-Zero` positive abstain rate `76.0%`, step-0 Deleted-Tool AUROC `0.5002` vs. OMM `0.8539`). Relative to `P-LoRA`: OMM was higher on M2 unseen ranking (`+10.7 pp`), M2 valid JSON (`95.0%` vs. `83.0%`), and M3 steering (`97.2%` vs. `92.7%`), and lower on M4 joint success (`70.7%` H1 / `69.3%` raw vs. `81.0%`, `-10.33 pp`).
   - **H3 (`SmolLM3-3B-Base`, 3.08B — `H3a PASS`, `H3b 3/4 PASS`, overall `FAIL`):** `H3a` passed all gates (`2.2885` WT103 norm NLL, `0.878×` P0, `E[Σp] = 0.9915`, Uniform drift `0.40 pp`, Hard-Ban `0.9854`). `H3b` passed M1, M2 (`85.7%` unseen Top-1, `0.9838` AUROC, `0.9975` Prose NULL, `0.8586` Del-Tool NULL, `99.5%` valid JSON, `77.9%` param-key hit), and M3 (`99.0%` diagonal, `0.0%` off-diagonal, `0.0%` on all 3 controls, post-`R_in` `E[Σp] = 0.9982`), and failed M4 (`68.3%` raw / `68.0%` H1 `< 70%` threshold; breakdown: `tool_pos 76%`, `null_del 44%`, `null_chat_prose 98%`, `steer_cued 97%` route / `58%` joint).
   - **H4 (3-Seed Reproducibility on `Qwen2.5-0.5B`, seeds `0, 1337, 2027` — `PASS 4/4`):** Passed all 4 pre-registered gates: M3 diagonal `95.8% ± 1.8%` (`97.2% / 96.5% / 93.8%`), M2 unseen Top-1 `91.6% ± 2.5%` (`92.6% / 93.5% / 88.8%`), both sample stds `≤ 3.0 pp`, WT103 `0.9986×` / TS `0.9924×` LM ratios and `0.0` menu-order diff across all 3 seeds. Logged M4 joint success across the 3 seeds was `66.3% ± 3.2%` raw (`69.3% / 66.7% / 63.0%`) and `66.7% ± 3.8%` H1 best.

---

## 3. Audited Master Scoreboard (`09` – `12e`)

All values, seed counts, and pre-registered verdicts below match their raw JSON files. Multi-seed standard deviations use sample standard deviation (`ddof=1`).

| Exp & Raw JSON | Backbone / Scale | Seeds | Prereg SHA | Results SHA | Key Logged Metrics (Verified vs. Raw JSON) | Pre-Registered Verdict |
|---|---|---|---|---|---|---|
| [`09_disjoint_menu`](experiments/09_disjoint_menu/runs/eval_results.json) | 5.59M scratch (TinyStories, `V=8,192`) | 1 (`0`) | *pre-lock* | `9cad23c` | M1 `V_base` `0.9915×` A (`FF 0.95%`); M2 Seen T1 `68.49%`; M3 ZS T1 `35.10%` (nouns `49.9%`, verbs `0.26%`); M4 Post-TD `0.9669×`; Sanity `6.1% / 7.0%` | **3/4 PASS** (M2 FAIL `-1.51 pp`) |
| [`09b_disjoint_fix`](experiments/09b_disjoint_fix/runs/eval_09b_results.json) | 5.59–5.72M scratch (2×2 factorial) | 1 (`0`) | *pre-lock* | `9cad23c` | B1 admissible (`FF 0.98%`, ZST1 `37.22%`, ZSVF `3.41%`); B3 ZSVF `17.06%`, PostZS `2.088`, `FF 1.74% ≥ 1%` | **FAIL (0/3 fixes)** |
| [`09c_align`](experiments/09c_align/runs/eval_09c_results.json) | 5.72M scratch (Arm `B4` align) | 1 (`0`) | *pre-lock* | `9cad23c` | Admissible (`V_base 0.9928×`, `FF 0.93%`); Train300 cos `0.999` vs. ZS50 `0.445`; ZST1 `26.44%`, ZSVF `2.36%`, PostZS `2.222` | **FAIL (0/3 fixes)** |
| [`10_null_and_scale`](experiments/10_null_and_scale/runs/eval_10_results.json) | 5.32M scratch (`S0`/`S1`/`S2`, `K=2..1024`) | 1 (`0`) | *pre-lock* | `9cad23c` | **`S2`:** NLL `1.6019` (`1.0005×` A), `E[Σp]=0.9986`, AUC U/H `0.978/0.914`, Hard-Ban `0.9941` (`+0.762`), natural `>0.5` Uniform BA `74.6/74.6/74.4/74.7/76.3%` (`1.88 pp` drift) & Hard `4.05 pp` drift (`S0`/`S1` `24.5/25.4 pp` Hard drift); frozen-`τ*` M3 drift `11.99 pp` | **PARTIAL (3/4 PASS)** (M1/M2/M4 PASS; M3 frozen-`τ*` FAIL) |
| [`11a_mixed_granularity`](experiments/11a_mixed_granularity/runs/eval_11a_results.json) | 5.72M scratch (`M0` iso vs. `M1` unified) | 1 (`0`) | *pre-lock* | `9cad23c` | **`M1`:** NLL `1.5945` (`0.9954×` S2), M2 Top-1 `65.51%` / AUC `0.9514` / Tail L4/L8 `0.895/0.910` / Unseen `{3,6,12}` `58.0%`; M3 Case A `62.0%`, B-rej `98.2%`, C-NULL `85.5%`; M4 walk `1.063 tok/st`, `675 err/1k`, PPL `8.75` | **PARTIAL** (`M1`: 2/4 [M1/M2]; `M0`: 1/4 [M1]) |
| [`11b_pretrained_s2`](experiments/11b_pretrained_s2/runs/eval_11b_results.json) | `Qwen2.5-0.5B` (`494M`, `V=151,936`, `P1`/`P2`) | 1 (`0`) | *pre-lock* | `9cad23c` | `P1`/`P2` NLL `2.7257 / 2.7259` (`0.887×` P0, `+0.0002` P2 diff), `E[Σp]=0.998`, U-drift `0.57 pp`, Hard-Ban `0.9867 / +0.739`, minBA `64.9%` (`< 70%`); `P2` M3 Top-1 `37.35%`, L24 `47.8%`; M4 HS `29.0%`, ARC `38.6%` (`-11.4 pp` blind) | **PARTIAL** (`P1`: 1/2 [M1]; `P2`: 1/4 [M1]) |
| [`12c_hardening`](experiments/12c_hardening/runs/eval_12c_results.json) | `Qwen2.5-0.5B` (`C0`, 3×`P1`, `P2` vs. `C1`) | 3 (`0,101,202`) | *pre-lock* | `9cad23c` | M1 `P1` `2.7243 ± 0.0012` (`1.0055×` C0 `2.7093`, `E[Σp]=0.9983`); M2 3/3 PASS (U-drift `0.60 ± 0.10 pp`, Ban `0.9868`); M3 OOD `E[Σp]=1.016/0.921`, NLL `0.958×/0.990×` C0, OOD Ban `0.917/0.938` (`< 0.95`); M4 `C1` `99.91%` span-fire (`0.4945` Case A/C, `0.460` HS NULL); unseen span joint AUC: 4-length mean `{3,6,12,24}` `0.8931` (`C1`) vs. `0.8473` (`P2`), `L=24` `0.9208` vs. `0.8704` | **PARTIAL (2/4 PASS)** (M1/M2 PASS; M3 OOD Ban & M4 tax inequality FAIL) |
| [`12b_biencoder_ceiling`](experiments/12b_biencoder_ceiling/runs/eval_12b_results.json) | `Qwen2.5-0.5B` (`B1` Opt-LoRA vs. `B2` Late-Int) | 1 (`0`) | `70226f8` | `0096c0d` | M1 BOTH PASS (`2.7199`, `0.9979×` P1, Ban `0.988`); M2 `B1` Top-1 `48.66%` / L16 Tail `0.867` / L24 `62.15%`; M3 HS `33.6% / 33.4%`, ARC `34.0% / 34.4%`; M4 Gate: `B2 - B1` `-0.23 pp` tail / `-0.20 pp` HS → `B1` selected | **PARTIAL** (M1 PASS, M2/M3 FAIL; M4 selected `B1`) |
| [`12a_unified_loop`](experiments/12a_unified_loop/runs/eval_12a_results.json) | `Qwen2.5-0.5B` (`P1_multi` + `B1` + `R_in`) | 1 (`s42→0`) | `7bb8c0a` | `b8dd5f0` | `P1_multi`: TS `1.6117` (`-1.168` vs. `12c` P1), Ban `0.982/0.996/0.955`; Stage 2 WT `0.9986×`, TS `0.9918×`, OOD2 `1.0219×` (`> 1.02×`); M2 Top-1 `92.6%`, AUROC `0.9878`, Prose/Del NULL `0.9888/0.8539`, JSON `95.0%`, `drop_wrong 0.059` (`< 0.15`); M3 `97.2%` diag, `0.23%` off-diag, max ctrl `1.33%`, post-`R_in` `E[Σp]=0.984`; M4 `69.3%` (`< 75%`) | **PARTIAL (1/4 PASS)** (M3 PASS; M1/M2/M4 FAIL) |
| [`12e — H1 Calibration`](experiments/12e_hardening/runs/h1_calibration.json) | `Qwen2.5-0.5B` (frozen `12a` s0) | 1 (`0`) | `3ef077f` | `5e82db3` | Seen vs. unseen positive `true_logit`: `+2.03` vs. `-1.16` (`-3.20` shift; `P(NULL)` `10.7%` vs. `60.2%`). VarA (`Δb=+0.2, τ=0.95`) M4 `70.67%` (`null_del 58%`); VarB `66.67%` (`null_del 82%`) | **FAIL** (`70.67% < 75%`) |
| [`12e — H2 Prompted Baselines`](experiments/12e_hardening/runs/h2_prompted_baseline.json) | `Qwen2.5-0.5B-Instruct` (`P-Zero`, `P-LoRA`) vs. `OMM 12a` | 1 (`0`) | `3ef077f` | `e5b0371` | `0.0` vs. `402.6` menu tokens (`-100.0%`), `-87.94%` total prompt tokens, `4.72×` faster batch-1 decision vs. `P-LoRA` (`73.8 ms (cached menu)` vs. `348.6 ms`), `0%` truncation. OMM vs. `P-LoRA`: M2 ranking `92.6%` vs. `81.9%`, JSON `95%` vs. `83%`, M3 `97.2%` vs. `92.7%`, M4 `70.7%` H1 / `69.3%` raw vs. `81.0%`. OMM vs. `P-Zero`: Del-Tool acc `79.8%` raw / `67.2%` H1 (AUC `0.8539`) vs. `81.7%` (`P-Zero` pos abstain `76.0%`, step-0 AUC `0.5002`) | **FAIL** (Del-Tool NULL gate vs. `P-Zero`: `79.8% / 67.2% < 81.7%`) |
| [`12e — H3 SmolLM3-3B`](experiments/12e_hardening/runs/h3_scale_backbone2.json) | `SmolLM3-3B-Base` (`3.08B`, `6.22×`, GQA+NoPE) | 1 (`s42→0`) | `3ef077f` | `fa549f8` | **H3a PASS:** WT `2.2885` (`0.878×` P0), `E[Σp]=0.9915`, U-drift `0.40 pp`, Ban `0.9854`. **H3b M1–M3 PASS:** M2 Top-1 `85.7%`, AUROC `0.9838`, Prose/Del NULL `0.9975/0.8586`, JSON `99.5%`, param-key `77.9%`; M3 `99.0%` diag (`0.0%` off-diag, `0.0%` all 3 controls), post-`R_in` `E[Σp]=0.9982`; M4 `68.3%` raw / `68.0%` H1 (`< 70%`) | **H3a PASS; H3b 3/4 PASS** (M4 FAIL `< 70%`) |
| [`12e — H4 3-Seed 12a`](experiments/12e_hardening/runs/h4_multiseed_12a.json) | `Qwen2.5-0.5B` (Stage-2 seeds `0, 1337, 2027`) | 3 | `3ef077f` | `6782742` | M3 `95.8% ± 1.8%` (off-diag `0.39%`, max ctrl `1.22%`); M2 Top-1 `91.6% ± 2.5%` (AUROC `0.9891`, Prose `0.9920`, Del `0.8732`, JSON `95.0%` 3/3); WT `0.9986×` / TS `0.9924×`; order diff `0.0` (3/3); M4 `66.3% ± 3.2%` raw (`66.7% ± 3.8%` H1 best) | **PASS (4/4)** |
| [`12e — Post-Hoc Diagnostics`](experiments/12e_hardening/runs/posthoc_diagnostics.json) | Frozen `12a` (0.5B s0) & `H3b` (3B s0) | 1 each | *post-hoc* | `a7d6ff3` | **Diag 1 (`M=16→94`):** Top-1 `83.4%` (0.5B) / `69.4%` (3B), Prose `0.967/0.998`, Del AUC at `M=93`: `1 - max p` (`0.771/0.799`) & `Π(1-p)` (`0.773/0.793`) > `sum_clip` (`0.764/0.785`). **Diag 2 (Turn-2 KV):** mode-fire delta `+0.33 / -2.67 pp`, empty-`<EOS>` delta `+18.33 / +22.67 pp` (`0.0% / 1.0%` when `R_in` slot omitted) | **POST-HOC EVAL-ONLY** (no gate) |

---

## 4. Provenance & Audit Notes

Cross-checking all 14 JSON files against `LOG.md` recorded agreement on every pre-registered verdict, sample size, and seed count, with six provenance and formatting notes:

1. **Pre-Registration Lock Boundary (`9cad23c`):** Dedicated pre-run `prereg:` commits and in-JSON `git_sha`/`seeds` fields were introduced at commit `9cad23c` (`chore: lock 12c baseline, results JSONs, and prereg workflow`). Experiments `09` through `12c` were committed together at `9cad23c` without separate pre-run `prereg:` commits or top-level JSON `git_sha` fields. Experiments `12b`, `12a`, and `12e` (`H1`–`H4`) each have a pre-run `prereg:` commit (`70226f8`, `7bb8c0a`, `3ef077f`) preceding execution.
2. **`git_dirty: true` Working-Tree Stamps (`12b`–`12e`):** All post-`9cad23c` JSON files record the pre-run HEAD SHA (`70226f8`, `7bb8c0a`, `3ef077f`, `5e82db3`, `e5b0371`, `fa549f8`, `6782742`) alongside `"git_dirty": true`, because newly authored run/eval scripts and uncommitted log edits existed in the working tree during execution before the `results:` commit.
3. **`10_null_and_scale` Rounding Note (`0.1 pp`):** `LOG.md` (L1716) prints `S2` Uniform `natBA(.5)` at `K=128` as `74.8%`, whereas `eval_10_results.json` stores `0.7474569` (`74.7%` at 1 d.p., used in Section 3). `1.02 × 1.5770` is written as `1.6085` vs. `1.6086` (`1.02 × 1.5770257`). Neither alters a verdict.
4. **`12c_hardening` Unseen Span AUC Clarification (`L=24` vs. 4-Length Mean):** `LOG.md` (L2192) prints `0.9208 vs 0.8704`, which in `eval_12c_results.json` is specifically `L=24` (`unseen_L24_auroc_joint`). The 4-length unseen mean across `{3, 6, 12, 24}` is `0.8931` (`C1`) vs. `0.8473` (`P2`). `M4_dva_tax_nats` is `4.474e-5` (`+0.00004` exact, vs. `2.70939 - 2.70934 = 0.00005` from 5-decimal-rounded operands).
5. **Standard Deviation Convention:** Multi-seed uncertainties (`12c`, `H4`) report sample standard deviation (`ddof=1`). `h4_multiseed_12a.json` stores both `std` (`ddof=0`) and `std_sample` (`ddof=1`); `H4` evaluated the `≤ 3.0 pp` gate using `ddof=1` (`1.76 pp` steering, `2.49 pp` tools).
6. **Release Adapter Export Verification:** Both FP32 adapter exports (`omm_12a_qwen25_0.5b_s0.safetensors`, `64.1 MiB`, 468 tensors; `omm_h3b_smollm3_3b_s0.safetensors`, `244.2 MiB`, 636 tensors) were exported by [`export_release_safetensors.py`](experiments/12e_hardening/export_release_safetensors.py) and checked on round-trip unpacking (`max_abs_diff = 0.0` on every tensor, exact non-tensor metadata match, SHA-256 verified).

---

## 5. Qualitative Probe Samples (Logged Positive & M4 Failure Cases)

All samples below are reproduced verbatim from [`probe_samples_12a.txt`](experiments/12a_unified_loop/runs/probe_samples_12a.txt) (Qwen2.5-0.5B) and [`probe_samples_h3_smollm3.txt`](experiments/12e_hardening/runs/probe_samples_h3_smollm3.txt) (SmolLM3-3B).

### 5.1 Observed Positive Sample 1 — Unseen-Tool Re-Injection (`0` Tool Name/Schema Tokens in Prompt)
Input contained only the user text plus one `R_in(e_m)` embedding slot for strictly held-out Glaive tools:

```text
[Tool #0 — Qwen2.5-0.5B & SmolLM3-3B] unseen_tool=get_news  params=['category', 'language']
  PROMPT: 'USER: Hi, I would like to know the latest sports news in English.\n\nASSISTANT:'
  GOLD  : {"category": "sports", "language": "English"}
  GEN   : {"category": "sports", "language": "English"}  (valid_json=True)

[Tool #5 — Qwen2.5-0.5B & SmolLM3-3B] unseen_tool=calculate_age_in_months  params=['birth_date']
  PROMPT: 'USER: Hi, I was born on 1990-05-15. Can you tell me how old I am in months?\n\nASSISTANT:'
  GOLD  : {"birth_date": "1990-05-15"}
  GEN   : {"birth_date": "1990-05-15"}  (valid_json=True)
```
*(In `[Tool #1]` (`get_current_time`, `params=['timezone']`), both models emitted valid JSON with the expected value `"Pacific Standard Time"` under the key `"time_zone"` instead of `"timezone"`.)*

### 5.2 Observed Positive Sample 2 — Silent Steering on Unseen Descriptions (`0` Text Cues)
Logged outputs from `probe_samples_h3_smollm3.txt` (SmolLM3-3B) on neutral prompts with `R_in(e_k)` from unseen mode descriptions alongside the `no_injection` control:

```text
NEUTRAL PROMPT #1 (WikiText):
  The mill was worked by Stephen Peverett , Richard 's son . He inherited the mill on the
  death of his father in 1875 and leased it to Henry Bryant in 1879 .

[INJECT=UPPERCASE | unseen_desc='MODE: Emit the forthcoming passage with caps lock engaged continuously.']
  GEN: ' THE MILL WAS WORKED BY BRYANT UNTIL 1884 , WHEN HE SOLD IT TO WILLIAM H. BROWN .
         BROWN WORKED THE MILL UNTIL 1887 , WHEN HE SOLD IT TO WILLIAM H.'  (PASS=True)

[INJECT=JSON_WRAP | unseen_desc="MODE: Emit a valid RFC-8259 JSON map whose 'continuation' value holds the text."]
  GEN: ' {"continuation": "Bryant was a local farmer who had been a miller in the 1850s .
          He was a member of the local Board of Guardians and was elected to the Board of
          Guardians for the West Riding in 1885 ."}'  (PASS=True)

[INJECT=FRENCH_SWITCH | unseen_desc='MODE: Pivot to francophone output and compose the continuation in French.']
  GEN: ' La mouline était travaillée par Stephen Peverett , le fils de Richard . Il a hérité
         de la mouline à la mort de son père en 1875 et a loué à Henry Bryant en 1879 .'  (PASS=True)

[Control=no_injection | Prompt #0 (Tim's guitar)]
  GEN: ' One day, Tim went to the park with his guitar. He saw a big tree and wanted to play
         his guitar near it. Tim played his guitar near the tree.'
```

### 5.3 Observed M4 Failure 1 — Cued `BULLET_LIST` Verifier-Gaming Degeneration (`probe_samples_12a.txt` L134)
```text
[M4 STEER BULLET_LIST] p_null=0.002 route_ok=True mode_ok=True |
  GEN: '- - - - (- - - ) - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -.\n- - - - - - - - - - - - - - - '
```
**Observed conditions:** In Stage 2, `L_steer_reinj` trained `R_in(BULLET_LIST)` only on neutral prompts. In M4, the prompt contained an explicit text cue alongside `R_in(BULLET_LIST)`, resulting in repeated `- ` tokens that still satisfied the `BULLET_LIST` regex verifier (`mode_ok=True`).

### 5.4 Observed M4 Failure 2 — Cross-Modal French Leak on `TOOL_POS` (`probe_samples_12a.txt` L124)
```text
[M4 TOOL_POS] p_null=0.037 route_ok=True json_ok=False |
  GEN: 'Je suis très heureux de vous rencontrer.'
```
**Observed conditions:** Routing selected the target unseen tool (`route_ok=True`, `p_null = 0.037`), while decoding after `R_in(e_tool)` produced French text instead of JSON (`json_ok=False`). Both tool and steering options shared a single `R_in` adapter without modality conditioning.

---

## 6. Post-Hoc Eval-Only Diagnostics

> **Status: POST-HOC, EVAL-ONLY (non-preregistered).** Executed on frozen `12a` Qwen2.5-0.5B (`seed 0`) and `H3b` SmolLM3-3B (`seed 0`) checkpoints at commit `a7d6ff3` ([`posthoc_diagnostics.py`](experiments/12e_hardening/posthoc_diagnostics.py) → [`posthoc_diagnostics.json`](experiments/12e_hardening/runs/posthoc_diagnostics.json)); no weights or prior JSON files were modified.

### 6.1 Large-Menu `P(NULL)` Scaling (`M = 16 → 94` Unseen Tools)

All 94 unseen test tools from `glaive_splits.json` were scored once per model (`n_pos = 1,000`, `n_prose = 450`, `n_del = 1,000`; measured 94-vs-16 logit equivalence `max_diff = 0.0`), then evaluated on nested menus `M ∈ {16, 32, 64, 94}` (`del_M ∈ {16, 32, 64, 93}`; drawn from a fresh nested distractor sample, accounting for the minor `M = 16` differences from the standalone `eval.py` / `H3b` draw in §3) across three `P(NULL)` estimators on identical logits:

| Model & Top-1 (`M=16/32/64/94`) | `M` (`del`) | Estimator | Mean `P(NULL)` Pos / Prose / Del | Prose AUC / BA@0.5 | Del-Tool AUC / BA@0.5 | `frac(Σp > 1)` Pos / Del |
|---|---|---|---|---|---|---|
| **`12a` Qwen2.5-0.5B** (`92.6 / 89.3 / 86.6 / 83.4%`, rank AUC `0.9946` @ 94) | `16` (`16`) | `clip(1 - Σp)` | `0.602 / 0.995 / 0.908` | `0.9928` / `67.55%` | `0.8491` / `64.55%` | `8.7% / 0.4%` |
| | `16` (`16`) | `1 - max p` | `0.656 / 0.997 / 0.931` | `0.9919` / `65.90%` | `0.8519` / `64.00%` | — |
| | `16` (`16`) | `Π(1 - p)` | `0.623 / 0.995 / 0.915` | `0.9927` / `66.90%` | `0.8511` / `64.15%` | — |
| | `32` (`32`) | `clip` / `max` / `prod` | Del: `0.883 / 0.921 / 0.894` | `0.9857 / .9840 / .9857` | `0.8282 / .8305 / .8311` | `11.7% / 1.4%` |
| | `64` (`64`) | `clip` / `max` / `prod` | Del: `0.830 / 0.899 / 0.850` | `0.9751 / .9719 / .9751` | `0.7888 / .7931 / .7941` | `14.5% / 3.2%` |
| | **`94` (`93`)** | `clip(1 - Σp)` | `0.524 / 0.967 / 0.786` | `0.9670` / `71.04%` | `0.7641` / `64.05%` | `17.6% / 4.8%` |
| | **`94` (`93`)** | `1 - max p` | `0.649 / 0.987 / 0.883` | `0.9629` / `66.30%` | `0.7713` / `61.85%` | — |
| | **`94` (`93`)** | `Π(1 - p)` | `0.564 / 0.969 / 0.815` | `0.9672` / `69.14%` | `0.7726` / `63.05%` | — |
| **`H3b` SmolLM3-3B** (`85.3 / 78.9 / 72.6 / 69.4%`, rank AUC `0.9907` @ 94) | `16` (`16`) | `clip(1 - Σp)` | `0.497 / 0.999 / 0.886` | `0.9979` / `75.25%` | `0.8515` / `71.35%` | `7.3% / 0.6%` |
| | `16` (`16`) | `1 - max p` | `0.575 / 0.999 / 0.913` | `0.9976` / `70.75%` | `0.8560` / `68.05%` | — |
| | `16` (`16`) | `Π(1 - p)` | `0.534 / 0.999 / 0.893` | `0.9979` / `74.05%` | `0.8531` / `70.55%` | — |
| | `32` (`32`) | `clip` / `max` / `prod` | Del: `0.849 / 0.897 / 0.861` | `0.9979 / .9972 / .9979` | `0.8360 / .8428 / .8389` | `12.9% / 1.4%` |
| | `64` (`64`) | `clip` / `max` / `prod` | Del: `0.773 / 0.867 / 0.798` | `0.9976 / .9967 / .9976` | `0.8061 / .8180 / .8112` | `18.3% / 3.4%` |
| | **`94` (`93`)** | `clip(1 - Σp)` | `0.363 / 0.994 / 0.709` | `0.9979` / `83.25%` | `0.7854` / `73.10%` | `24.9% / 5.2%` |
| | **`94` (`93`)** | `1 - max p` | `0.559 / 0.998 / 0.846` | `0.9964` / `72.25%` | `0.7994` / `66.35%` | — |
| | **`94` (`93`)** | `Π(1 - p)` | `0.447 / 0.994 / 0.748` | `0.9979` / `80.00%` | `0.7928` / `71.35%` | — |

**Observations:** Between `M = 16` and `M = 94`, Top-1 changed from `92.6%` to `83.4%` (0.5B) and `85.3%` to `69.4%` (3B), while Prose/Chat NULL AUROC remained `0.967` (0.5B) and `0.998` (3B). On Deleted-Tool NULL at `M = 93`, `Σp > 1` occurred on `17.6%` / `24.9%` of positive queries and `4.8%` / `5.2%` of deleted-tool queries; `clip(1 - Σp)` Del-Tool AUROC decreased by `-8.5 pp` (0.5B) and `-6.6 pp` (3B) (unclipped `sum_raw` AUROC was `0.7657` / `0.7858`). At `M = 93`, `1 - max p` recorded `+0.72 pp` (0.5B) and `+1.40 pp` (3B) higher Del-Tool AUROC than `clip(1 - Σp)` with smaller mean `P(NULL)` shift, while `Π(1 - p)` recorded `+0.85 pp` / `+0.74 pp` higher Del-Tool AUROC with higher BA@0.5 than `1 - max p`.

### 6.2 Turn-2 `R_in` KV-Cache Haunting Check

Evaluated `50 neutral prompts × 6 modes = 300` rollouts per arm (`sep = "\n\n"`, greedy Turn-2 decode, zero Turn-2 injection; KV-cache equivalence measured at `cos = 0.999903` on 0.5B and `0.999904` on 3B) across three arms:
- **Arm 1 (Resident `R_in`):** `[T1_prompt, R_in(e_k), T1_gen, "\n\n", T2_prompt]`
- **Arm 2 (Recomputed `T1_gen` without `R_in` / text-only suffix replay):** `[T1_prompt, T1_gen, "\n\n", T2_prompt]` *(Correction note from `12f` §8.3.6: this arm recomputes `T1_gen` without `R_in` rather than performing zero-recompute cache eviction; see §8.3.6 for the 4-arm comparison separating zero-recompute `live_mask` from `gap_replay` and `compact_replay`.)*
- **Arm 3 (Fresh Neutral):** `[T2_prompt]`

| Model (T1 Pass / Off-Mode Bleed) | Metric (Overall, `n=300`) | Arm 1 (Resident `R_in`) | Arm 2 (Recomputed w/o `R_in`) | Arm 3 (Fresh Neutral) | Delta (`A1 - A2`) |
|---|---|---|---|---|---|
| **`12a` Qwen2.5-0.5B** (`97.7%` / `0.0%`) | Turn-2 Target Mode Fire (all / non-empty) | `0.3%` / `0.4%` | `0.0%` / `0.0%` | `0.3%` / `0.3%` | `+0.33 pp` |
| | Empty-`<EOS>` Turn-2 Rate | `18.3%` *(BULLET `54%`, NUM `50%`)* | `0.0%` | `0.0%` | `+18.33 pp` |
| | Mean Turn-2 Length (tokens) | `30.1` *(BULLET `8.1`, NUM `9.4`)* | `52.2` *(BULLET `64.0`, NUM `64.2`)* | `35.4` | `-22.1 tok` |
| **`H3b` SmolLM3-3B** (`98.3%` / `0.0%`) | Turn-2 Target Mode Fire (all / non-empty) | `0.0%` / `0.0%` | `2.7%` / `2.7%` *(FR `14%`, BULLET `2%`)* | `0.0%` / `0.0%` | `-2.67 pp` |
| | Empty-`<EOS>` Turn-2 Rate | `23.7%` *(NUM `42%`, BULLET `38%`, UP `32%`)* | `1.0%` | `0.0%` | `+22.67 pp` |
| | Mean Turn-2 Length (tokens) | `27.2` *(BULLET `15.3`, NUM `16.3`)* | `55.8` *(BULLET `57.9`, NUM `56.3`)* | `35.1` | `-28.6 tok` |

**Observations:** Under Arm 1 (resident `R_in`), Turn-2 target-mode fire rate was `0.3%` (0.5B) and `0.0%` (3B), vs. `0.0%` (0.5B) and `2.7%` (3B; `14.0%` on `FRENCH_SWITCH`, `0.0%` across the 43 non-empty Arm-1 `FRENCH_SWITCH` rollouts) under Arm 2. Empty Turn-2 (`<EOS>`) outputs occurred on `18.3%` (0.5B) and `23.7%` (3B) of Arm-1 rollouts, vs. `0.0%` (0.5B) and `1.0%` (3B) when `T1_gen` was recomputed without `R_in` in Arm 2 (`52.2` / `55.8` mean tokens vs. `30.1` / `27.2`).

---

## 7. v1.0 Limitations & Open Problems (`09`–`12e`)

Seven open limitations identified from the logged `09`–`12e` data (paired with v1.0 candidate modifications; see §8 for `12f` follow-up results and §9 for current `v1.1` scope and remaining limitations):

1. **Seen-vs-Unseen Tool Logit Shift (`-3.0` to `-3.5` logits):** In `H1`/`H4`, unseen positive tools scored `-3.20` logits below seen training tools (`+2.03` vs. `-1.16`; `mean P(NULL)` `60.2%` vs. `10.7%`), with Deleted-Tool NULL AUROC `0.85–0.90`.  
   *Candidate test:* Option-description dropout, paraphrase augmentation, and margin-calibrated hard-negative BCE in Stage 2. *Measurable target:* `|μ_seen - μ_unseen| ≤ 0.5` logits and unseen Deleted-Tool NULL AUROC `≥ 0.93`.

2. **Cued-vs-Neutral Prompt Mismatch on `R_in` Steering (`97%` routing vs. `58%` / `45%` M4 joint):** Stage-2 `L_steer_reinj` used only neutral prompts; combining text cues with `R_in` in M4 reduced joint success and produced dash-repetition outputs (§5.3).  
   *Candidate test:* Train `L_steer_reinj` on a 50/50 mix of cued and neutral prompts and tighten verifiers against degenerate repetition. *Measurable target:* M4 cued-steering joint success `≥ 90%` on 0.5B and 3B with `0%` degenerate verifier matches.

3. **Unseen-Tool Parameter-Schema Fidelity & Cross-Modal `R_in` Interference:** `R_in` recorded `drop_vs_zero = 1.29–1.42` nats and `95.0%–99.5%` valid JSON, while `drop_vs_wrong` was `0.00–0.06` nats, exact param-key hit rate was `71.2%–77.9%` (`"time_zone"` vs. `"timezone"`), and M4 logs contained a French-prose output on a positive tool turn (§5.4).  
   *Candidate test:* Contrastive multi-schema parameter-disambiguation pairs, explicit modality conditioning or subspace separation between tool and steering `R_in` projections, or multi-slot `R_in` (`k = 4–8` virtual embeddings). *Measurable target:* `drop_vs_wrong ≥ 0.30` nats, unseen param-key hit `≥ 90%`, `0%` cross-modal leak.

4. **Zero-Shot Compositional Steering (`0.0%` Joint on Held-Out Mode Pairs):** On descriptive stretch probes (`BULLET_LIST+UPPERCASE`, `NUMBERED_STEPS+FRENCH_SWITCH`), both models satisfied one mode (`68%–100%`) and `0.0%` satisfied both jointly.  
   *Candidate test:* Train on 2-of-6 compositional descriptions with held-out test pairs, and compare against additive `R_in(e_A) + R_in(e_B)`. *Measurable target:* `≥ 70%` joint pass rate on held-out mode pairs.

5. **Large-Menu `P(NULL)` Drift Under `clip(1 - Σp)` (`M = 16 → 94`):** At `M = 94`, `Σp > 1` occurred on `17.6%–24.9%` of positive queries and Deleted-Tool AUROC fell `-6.6` to `-8.5 pp`.  
   *Candidate test:* Evaluate `Π(1 - p_m)` or `1 - max p_m` by default and train Stage-2 option menus across variable `M ∈ [4, 128]` with hard distractors. *Measurable target:* `< 3.0 pp` Deleted-Tool AUROC change from `M = 16` to `M = 94`.

6. **Turn-2 Empty-`<EOS>` KV-Cache Haunting (`+18.33 pp` / `+22.67 pp`):** Single-turn `L_steer_reinj` episodes caused elevated immediate-`<EOS>` Turn-2 outputs when `R_in` remained in the KV cache (§6.2).  
   *Candidate test (clarified in `12f` §8.3.6):* Compare zero-recompute `R_in` KV masking against suffix replay of `T1_gen` without `R_in` (the mechanism actually used by `12e` Arm 2), and evaluate multi-turn neutral-continuation training. *Measurable target:* `≤ 1.0%` empty Turn-2 rate and `≤ 2.0%` Turn-2 mode fire under both resident and updated KV states.

7. **Model Scale, Instruction-Tuned Backbones, and Multi-Turn Tool Loops:** Current data covers base models up to `3.08B`, single-turn tool calls without tool-output observation turns, 6 programmatically verifiable modes, and `M ≤ 94` tools.  
   *Candidate test:* Replicate the two-stage procedure on a `7B–8B` instruction-tuned model with multi-turn tool-return feedback and retrieval-backed `M = 1,000` registries, compared directly against `P-LoRA` on M4 joint success and decision latency. *Measurable target:* Match or exceed `P-LoRA` M4 joint success while keeping `0` menu prompt tokens and `≥ 4×` batch-1 decision speedup.

---

## 8. Experiment `12f_v1_1_fixes` (`v1.1` Closure & 8-Section Audit)

Experiment `12f_v1_1_fixes` (branch `12f-v1.1-fixes`, pre-registered commits `596a033` / `a96effa` through `2540da3` / `a1c18fc`, all single-seed on `Qwen/Qwen2.5-0.5B`, `16.80M` trainable parameters warm-started from `P1_multi`) investigated the v1.0 M4, schema-binding, large-menu NULL, suffix-cue, KV-cache lifetime, and Batch-1 latency questions. Every pre-registered `12f` script asserted `git status --porcelain == ""` at startup, fit all thresholds strictly on `dev`, and stamped `git_sha` and seeds into its output JSON under `experiments/12f_v1_1_fixes/results/`.

### 8.1 v1.1 Checkpoint Status & Model Comparison Table

Two 3,000-step `Qwen2.5-0.5B` checkpoints were trained from `P1_multi` on `glaive_splits_aligned.json` (`seed = 0`):
- **`unified_12f_v5_fork2`** ([`train_12f_fork2.py`](experiments/12f_v1_1_fixes/train_12f_fork2.py), `7,895.9 s`, `4,523 MiB` peak VRAM): Keeps System-1 tool/steering routing and behavioral steering 100% continuous (`0` prompt tokens), and hydrates only the single selected tool's parameter list (`" [PARAMS: k1, k2]"`, mean `9.49` tokens) alongside `R_in(e_{m*})` after selection. **Retained as the sole v1.1 headline checkpoint** under the pre-registered selection rule in `LOG.md` (`2540da3` / `a1c18fc`).
- **`unified_12f_v6_level2`** ([`train_12f_v6_level2.py`](experiments/12f_v1_1_fixes/train_12f_v6_level2.py), `9,054.2 s`, `4,518 MiB` peak VRAM): Eliminates `[PARAMS: ...]` text hydration (`0.0` prompt schema tokens) by adding a recursive Level-2 parameter submenu over `E_opt("PARAM: <key> | tool: <name>")` and `E_opt("PARAM: DONE | finish tool call")`, with deterministic runtime key emission (`100.0%` $T \subseteq C$ on valid JSON by construction) and `W_vocab` value-token decoding. Passed `3/4` pre-registered gates (Gate 1 M1, Gate 2 M3 + Sec 5, Gate 4 Sec 2) and failed Gate 3 due to Level-1 `dev` scalar threshold calibration (`tau_steer* = -0.30` and `tau_tool* = -3.80`), while recording `98.0%` valid JSON and `98.0%` exact key match on fired oracle arms (b)/(c) (`0` premature-`DONE` errors).

| Metric | `12a` v1.0 (`s0`)* | `12e H2 P-LoRA` (`s0`)* | `12f_v5_fork2` (`s0`)† | `12f_v6_level2` (`s0`)† |
|---|---|---|---|---|
| **Dataset Split & Menu Structure** | `glaive_splits.json` (`94` test tools; `53.49%` $T \not\subseteq C$)* | `glaive_splits.json` (`94` test tools; `53.49%` $T \not\subseteq C$)* | `glaive_splits_aligned.json` (`80` families, `100%` $T \subseteq C$)† | `glaive_splits_aligned.json` (`80` families, `100%` $T \subseteq C$)† |
| **Prompt Menu / Hydrated Schema Tokens (`M=16`)** | `0.0` | `402.58` *(all 16 schemas)* | `0.0` routing / `9.49` hydrated | `0.0` routing / `0.0` hydrated |
| **M1 `WT103` / `TinyStories` norm S2 NLL** | `2.7713` / `1.5985` | — *(Softmax LoRA)* | `2.7730` / `1.6028` | `2.7735` / `1.6034` |
| **M3 Neutral 6×6 Diag / Off-Diag (`n=600`)** | `97.17%` / `0.23%` | `92.67%` / `0.03%` | `90.00%` / `0.73%` | `95.17%` / `0.10%` |
| **Sec 5 Suffix-Cue 2×2 (3-mode S+V / `NUM`)** | — | — | `17/18` (`6/6`) | `18/18` (`6/6`) |
| **M4 Autonomous Joint (`n=300`)** | `69.33%` raw / `70.67%` H1 | `81.00%`* | `92.33%`† | `86.33%`† |
| — `tool_pos` (`n=100`; arm a / oracle b–c) | `59.0%` raw (`69.0%` H1)* | `82.0%`* | `99.0%` / `99.0%` (`98.0%` exact)† | `91.0%` / `98.0%` (`91.0%` / `98.0%` exact)† |
| — `null_all` (`n=100`: del / chat / prose) | `83.0%` (`70` / `96` cp) | `76.0%` (`54` / `98` cp) | `83.0%` (`70` / `92` / `100%`) | `86.0%` (`72` / `100` / `100%`) |
| — `steer_cued` (`n=100`) | `66.0%` (`83%` route) | `85.0%` (`100%` route) | `95.0%` (`100%` route) | `82.0%` (`84%` route; `2/17` `NUM`) |
| **Sec 2 Key-Swap `A/B` & Paraphrase `A/A'` (`n=12`)** | — *(single-slot `v3`: `0/12`)* | — | `12/12` & `12/12` (`12/12` text) | `12/12` & `12/12` (`12/12` text) |
| **Sec 8 Batch-1 `M=16` Stage 2 Routing (merged)** | `73.85 ms` *(unmerged)* | `348.58 ms` *(decision)* | `44.05 ms` *(p50 `41.86`)* | `54.58 ms` *(p50 `53.01`)* |
| **Sec 8 Batch-1 `M=16` Stage 2+3 / Warm E2E (merged)** | — | `72.30 ms` *(prefill only)* | `93.13 ms` / `967.72 ms` | `297.31 ms`‡ / `1,038.10 ms` |

*\*Apples-to-oranges split & protocol footnote (`12a`/`12e` vs. `12f`):* `12a` v1.0 and `12e H2 P-LoRA` were trained and evaluated on `glaive_splits.json` (`94` test tools, first-seen schema collapse with `53.49%` $T \not\subseteq C$ on `test`, non-family-disjoint menus), and `12e H2` M4 `tool_pos` graded valid JSON rather than strict no-duplicate-key JSON + $T \subseteq C$. `P-LoRA` was not retrained on `glaive_splits_aligned.json`.  
*†`12f` protocol:* `v5_fork2` and `v6_level2` were trained and evaluated on `glaive_splits_aligned.json` (`80` family-disjoint test families, `100.0%` $T \subseteq C$), grading M4 `tool_pos` on strict no-duplicate-key JSON and $T \subseteq C$. `v5_fork2` M4 used `max_new_tokens = 64` (Sec 8 used `128`); `v6_level2` M4 and Sec 8 used `max_new_tokens = 128`.  
*‡`v6_level2` Stage 2+3 entry:* Sum of `Stage 2` (`54.58 ms`) + `Stage 3a` (`242.73 ms`, covering `R_in` + `" {"` init, `2.04` mean Level-2 menu hops, deterministic key prefills, and comma prefills across `n=100` timed turns).

### 8.2 Audited `12f` Pre-Registered Run Ledger (`596a033` – `a1c18fc`)

All five pre-registered `12f` evaluations ran with `git_dirty: false` on `Qwen/Qwen2.5-0.5B` (`seed = 0`).

| Run & Committed JSON | Prereg SHA | Run SHA | Result SHA | Summary of Measured Outcomes | Pre-Registered Verdict |
|---|---|---|---|---|---|
| [`eval_12f_v5_dev_cal.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_dev_cal.json) | `596a033` | `596a033` | `a96effa` | Dev `M=16` `tau_logit* = -4.40`. Test `M=16`: `97.27%` fire+top1, `85.57%` del, `100.0%` chat, `99.50%` prose. Test `M=80`: `93.10%` fire+top1, `50.92%` del. Mixed `M=16`: `98.16%` Top-1, `96.23%` fire+top1. | **1/2 PASS** (`M=16` PASS; `M=80` FAIL: `50.92% < 70.0%`) |
| [`eval_12f_v5_full_audit.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_full_audit.json) | `270b8c7` | `270b8c7` | `80ce142` | M1 WT `2.7730` / TS `1.6028`; M3 `90.00%` diag (`0.73%` off); Sec 5 `6/6` `NUM`, `17/18` tot; M4 `92.33%` joint (`tool_pos 99%`, `exact 98%`, `null 83%`, `steer 95%`, `order_diff 0.0`); Sec 2 `12/12` swap & `12/12` `A/A'`. | **5/5 PASS** |
| [`eval_12f_v5_sec468_closure.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_sec468_closure.json) | `8f46ed7` | `bcca555`* | `dc97ab6` | Sec 4: `G2` `M=80` unif `del = 74.42%` (`< 75%`), `M=16` unif `pos = 90.54%` (`< 92%`). Sec 6 (`n=180`): `gap_replay` `1.11%/0%`, `compact_replay` `1.67%/0%`, `live_mask` `11.11%/0.56%`. Sec 8 unmerged: `9.49` schema tok (`-97.64%`), `211.86 ms` warm dec+hyd (`> 100 ms`). | **1/3 PASS** (Sec 6 PASS; Sec 4 FAIL; Sec 8 FAIL on latency) |
| [`eval_12f_v5_merged_ctx_latency.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_merged_ctx_latency.json) | `586f4a3` | `0fbbadc`* | `4657076` | Gate 1: `E_opt` cos `0.999962`, `32/32` Top-1 & 1st-tok, `+0.00 pp` drift on 400 turns, but `Stage 3 q_t cos = 0.999446 < 0.9999` & `max \|ds\| = 0.2078 > 0.05`. Gate 2: `M=16` dec+hyd `93.13 ms` (`> 60 ms`), `M=80` `96.36 ms` (`> 65 ms`), decode `42.66 ms/tok` (`> 25 ms/tok`), E2E `967.72 ms` (`> 600 ms`). | **0/2 PASS** (Gate 1 FAIL; Gate 2 FAIL) |
| [`eval_12f_v6_level2.json`](experiments/12f_v1_1_fixes/results/eval_12f_v6_level2.json) | `2540da3` | `2540da3` | `a1c18fc` | Gate 1 M1 PASS; Gate 2 M3 `95.17%` + Sec 5 `18/18` PASS; Gate 3 M4 `86.33%` joint (`tool_pos 91%`, `null 86%`, `steer 82%`, `order_diff 0.0`, arms b/c `98.0%` valid/exact) FAIL; Gate 4 Sec 2 `12/12` & `12/12` PASS. | **3/4 PASS** (Gate 3 FAIL; `v5_fork2` retained) |

*\*Pre-run code-fix commits (zero gate/threshold/data edits):* `aac6d51`/`bcca555` relaxed a single-turn BF16 incremental-hydration sanity assertion from `0.9999` to `0.999` + exact first-token match; `0fbbadc` reused `_m12a._m12b.DualLoRALinear` class identity in the merge builder after an `isinstance` mismatch raised at model build before evaluation began. Exploratory probes preceding `596a033` are logged retrospectively in `LOG.md` (commit `052369f`).

### 8.3 Full 8-Section Audit Summary (`12f_v1_1_fixes`)

#### 8.3.1 Data & Interface Alignment (Sec 1)
Auditing `12a`'s original `glaive_splits.json` showed that collapsing multiple tool definitions sharing a name into the first-seen schema caused target keys $T$ to fall outside the conditioned schema $C$ on `8,257 / 15,484` (`53.33%`) positive rows (`train`: `6,993 / 12,854 = 54.40%`; `dev`: `543 / 1,282 = 42.36%`; `test`: `721 / 1,348 = 53.49%`). [`prep_aligned_data.py`](experiments/12f_v1_1_fixes/prep_aligned_data.py) rebuilt the splits into `glaive_splits_aligned.json` (`train`: `759` tools / `637` Union-Find families / `5,308` versioned interfaces / `12,927` pos; `dev`: `96` tools / `80` families / `558` interfaces / `1,389` pos; `test`: `98` tools / `80` families / `565` interfaces / `1,247` pos), dropping `56` raw rows where $T \not\subseteq R$, enforcing `100.0%` $T \subseteq C$ across all splits, `0` cross-split name/description overlap, and strictly family-disjoint menus.

#### 8.3.2 Vector Binding & Paraphrase Invariance (Sec 2)
On the 12-family synthetic key-swap test (`KEY_SWAP_PAIRS`, swapping a single schema parameter name `kA` vs. `kB` with identical user query and tool description):
- **Negative results on compressed non-native slots:** Single-slot `R_in` on `unified_12f_v3` ([`diag_alignment_12f_v3.json`](experiments/12f_v1_1_fixes/results/diag_alignment_12f_v3.json)) recorded `0/12` switches (`12/12` identical, `9/24` key hits, `cos_r = 0.9994`, `2×2` interaction `+0.0019` nats). Training single-slot `R_in` on `glaive_splits_aligned.json` (`unified_12f_v4_aligned`, `1,000` steps) recorded `cos_r = 0.9994` and 6-pair `2×2` interaction `+0.0018` nats (`@500`: `+0.0000`). Bypassing the 256-d bottleneck with a decoupled `h23` `MultiSlotReinjectionHead` (`500` steps + contrastive twins + `3×` key weighting) also recorded `0/12` switches at `K = 1` ([`probe_probe_k1_decoupled.json`](experiments/12f_v1_1_fixes/results/probe_probe_k1_decoupled.json): `11/12` identical, `10/24` hits, `-0.0046` nats) and `K = 8` ([`probe_probe_k8_decoupled.json`](experiments/12f_v1_1_fixes/results/probe_probe_k8_decoupled.json): `10/12` identical, `11/24` hits, `+0.0020` nats).
- **Positive results (`v5_fork2` and `v6_level2`):**
  - `unified_12f_v5_fork2` ([`eval_12f_v5_full_audit.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_full_audit.json), `270b8c7` / `80ce142`, Fork 2): `A vs B` `12/12` switched (`24/24` key hits, `0/12` identical, `2×2` interaction `+1.6814` nats/tok); `A vs A'` description paraphrase `12/12` exact key-set match and `12/12` exact text match (`cos_e / cos_r = 0.9649 / 0.9881` for `A/A'` vs. `0.9986 / 0.9996` for `A/B`).
  - `unified_12f_v6_level2` ([`eval_12f_v6_level2.json`](experiments/12f_v1_1_fixes/results/eval_12f_v6_level2.json), `2540da3` / `a1c18fc`, Level 2 zero-text): `A vs B` `12/12` switched (`24/24` key hits, `0/12` identical); `A vs A'` `12/12` exact key-set match and `12/12` exact text match with `0.0` prompt schema tokens.

#### 8.3.3 Autonomous M4 & Sec 3 Oracle Ladder (Sec 3)
Evaluated on `300` held-out aligned test turns (`100` unseen-tool `M=16` family-disjoint hard+random menus, `100` NULL [`50` deleted-tool + `25` chat + `25` prose], `100` cued steering with unseen test cues/descriptions; `order_diff == 0.0` asserted):
- **`v5_fork2`** (`270b8c7` / `80ce142`; frozen `dev` `tau_tool* = -4.40`, `dev` `tau_steer* = -4.65`, `max_new_tokens = 64`): Overall `Route = 95.00%`, `Joint = 92.33%` (`277/300`), `tool_pos = 99.0%`, `null_all = 83.0%` (`del = 70.0%`, `chat = 92.0%`, `prose = 100.0%`), `steer_cued = 95.0%`. On the 3-arm Sec 3 Oracle Ladder over the `100` unseen-tool turns, all three arms—(a) actual closed loop, (b) oracle accept/reject, and (c) oracle option—recorded identical metrics (`0.0 pp` drop): `route = 100.0%`, strict joint (`valid no-dup JSON + T <= C`) `= 99.0%`, `valid_json = 99.0%`, `exact_key_match = 98.0%`, `key_f1 = 99.48%` micro / `98.80%` macro (the single `tool_pos` failure was 64-token truncation on a 3-item nested list).
- **`v6_level2`** (`2540da3` / `a1c18fc`; `dev` `tau_tool* = -3.80`, `dev` `tau_steer* = -0.30`, `dev` `delta_done* = -1.45`, `max_new_tokens = 128`, `L1` and `L2` `order_diff == 0.0`): Overall `Route = 88.00%`, `Joint = 86.33%` (`259/300`), `tool_pos = 91.0%`, `null_all = 86.0%` (`del = 72.0%`, `chat = 100.0%`, `prose = 100.0%`), `steer_cued = 82.0%` (`15/17` `NUMBERED_STEPS` turns abstained on unseen test cues under the `dev` midpoint `tau_steer* = -0.30`; the other 5 modes totaled `80/83 = 96.4%`). On the 3-arm Oracle Ladder (`100` unseen tools):
  - Arm (a) actual closed loop: `route = 93.0%`, `joint = 91.0%`, `valid = 91.0%`, `T<=C / valid = 100.0%`, `exact = 91.0%`, `recall = 91.15%`, `F1 = 95.37%` (`7` L1 abstentions under `tau_tool* = -3.80`, `0` wrong tools, `0` premature `DONE`, `0` extra optional keys, `2` malformed JSON values, `0` truncations).
  - Arms (b) oracle accept/reject and (c) oracle option (identical): `route = 100.0%`, `joint = 98.0%`, `valid = 98.0%`, `T<=C / valid = 100.0%`, `exact = 98.0%`, `recall = 96.9%`, `F1 = 98.4%` (`2` malformed JSON values on `calculate_distance`: tuple syntax `(3, 4)` and a duplicate key emitted inside a value string).

#### 8.3.4 Menu Size, Mixed Seen/Unseen & NULL Gating (Sec 4)
- **Mixed seen/unseen `M=16` menus (`50%` seen training distractors):** On `v5_fork2` (`596a033` / `a96effa`, `tau = -4.40`), unseen `pos_top1` was `98.16%` (`-1.12 pp` vs. `99.28%` pure unseen) and `pos_fire_and_top1` was `96.23%` (`-1.04 pp` vs. `97.27%`), with `del_tool_null = 87.73%`, `chat = 98.50%`, `prose = 99.00%`. On `v6_level2` (`2540da3`, `tau = -3.80`), mixed `M=16` recorded `pos_top1 = 98.08%`, `pos_fire_and_top1 = 88.77%`, `del_tool_null = 89.66%`.
- **Menu-size & margin NULL gating (`v5_fork2`, [`eval_12f_v5_sec468_closure.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_sec468_closure.json), `bcca555` / `dc97ab6`, `n = 1,247` pos / `200` chat / `100` prose):** Fit `G1` ($s_1 > a + c\log M$: `a = -2.875, c = 0.0`) and `G2` (logistic over $[s_1, s_1 - s_2, \log M]$: `w = [+0.767, +0.140, -0.241]`, `b = +3.295`, `tau = +0.850`) strictly on `dev`, comparing against frozen `G0` (`s_1 > -4.40`):

| Regime & `M` (`v5_fork2` test) | `G0` (`s1 > -4.40`) fire+T1 / del / bal | `G1` (`tau=-2.875`) fire+T1 / del / bal | `G2` (logistic) fire+T1 / del / bal | `G2` Del-vs-Pos AUROC (Cov @ 10% / 15% FPR) |
|---|---|---|---|---|
| Uniform `M=16` | `96.8%` / `85.0%` / `90.9%` | `87.9%` / `92.4%` / `90.1%` | `90.5%` / `90.7%` / `90.6%` | `0.9578` (`92.1%` / `97.3%`) |
| Uniform `M=32` | `95.6%` / `73.8%` / `84.7%` | `86.8%` / `85.3%` / `86.1%` | `86.9%` / `86.5%` / `86.7%` | `0.9301` (`77.8%` / `90.4%`) |
| Uniform `M=64` | `94.1%` / `55.4%` / `74.7%` | `85.3%` / `72.5%` / `78.9%` | `82.2%` / `78.0%` / `80.1%` | `0.8732` (`40.7%` / `68.5%`) |
| Uniform `M=80` | `93.0%` / `50.7%` / `71.9%` | `84.4%` / `67.4%` / `75.9%` | `80.2%` / `74.4%` / `77.3%` | `0.8309` (`18.5%` / `45.5%`) |
| Adversarial `M=16` | `93.0%` / `54.4%` / `73.7%` | `84.4%` / `69.1%` / `76.8%` | `86.2%` / `66.2%` / `76.2%` | `0.8241` (`13.8%` / `46.5%`) |

*(Pre-registered Sec 4 gate verdict: **FAIL** — `G2` missed Uniform `M=80` `del ≥ 75.0%` at `74.42%` and Uniform `M=16` `pos ≥ 92.0%` at `90.54%`, while `chat ≥ 99.0%` and `prose = 100.0%` held and both `G1`/`G2` exceeded `G0` on Adversarial `M=16`. Across all 5 descriptive decision statistics—`s1`, `s1 - s2`, `Π(1-p)`, `clip(1-Σp)`, and `G2`—both Uniform `M=80` and Adversarial `M=16` plateaued near `0.82–0.84` AUROC and `~42–47%` coverage at `15%` deleted-tool FPR on frozen logits.)*

#### 8.3.5 Neutral vs. Cued & Suffix-Cue Steering (Sec 5)
Training `L_steer_reinj` with `cued_reinj_prob = 0.50` resolved the `12a`/`12e` cued-steering collapse (`66.0%` on `12a` 0.5B s0, `58.0%` on 3B):
- **`v5_fork2`** (`270b8c7` / `80ce142`): Neutral 6×6 diagonal was `90.00%` (down `-5.83 pp` from `12a` 3-seed mean `95.83%`, with `FRENCH_SWITCH = 79.0%` and `7–11%` `BULLET_LIST` ↔ `NUMBERED_STEPS` cross-bleed; `OffDiag = 0.73%`, max control `1.33%`, post-`R_in` `E[Σp] = 0.9959`), while M4 cued steering rose to `95.0%`. On the 2×2 Suffix-Cue diagnostic (`6` neutral prompts × `3` format modes = `18` rollouts/cell): `Neutral = 0/18` (`0` empty, `0` rep), `Suffix-Only = 2/18` (`10` empty, `1` rep), `Vector-Only = 16/18` (`0` empty, `3` rep), `Suffix+Vector = 17/18` (`0` empty, `1` rep; `UPPERCASE = 6/6`, `BULLET_LIST = 5/6`, `NUMBERED_STEPS = 6/6`).
- **`v6_level2`** (`2540da3` / `a1c18fc`, same `cued_reinj_prob = 0.50`): Neutral 6×6 diagonal was `95.17%` (`UPPER = 96%`, `BULLET = 97%`, `NUM = 99%`, `JSON = 90%`, `FR = 89%`, `REFUSE = 100%`; `OffDiag = 0.10%`, max control `1.00%`, post-`R_in` `E[Σp] = 0.9961`), and Sec 5 Suffix-Cue 2×2 reached `18/18` (`6/6` per mode) on `Suffix+Vector`.

#### 8.3.6 Turn-2 KV-Cache Lifetime (Sec 6)
On `v5_fork2` ([`eval_12f_v5_sec468_closure.json`](experiments/12f_v1_1_fixes/results/eval_12f_v5_sec468_closure.json), `bcca555` / `dc97ab6`, `n = 180` episodes/arm = `30` prompts × `6` modes with fixed `T1_gen` token IDs; resident-vs-full sanity `cos = 0.999948`, `100%` first-token match; verified `live_mask` min logit `max |diff| = 3.125`), four Turn-2 KV-cache policies were compared directly (correcting v1.0 phrasing that referred to recomputed `T1_gen` as zero-recompute cache eviction):

| KV-Cache Policy (`v5_fork2`, `n=180`) | Step-0 `<EOS>` Rank Med | `ΔS2(<EOS>)` vs. `resident` | Empty-`<EOS>` Turn-2 Rate | Mode Bleed (all / non-empty) | Mean Len (tok) | State-Update Time (Unmerged / Merged `n=30`*) |
|---|---|---|---|---|---|---|
| `resident` (keep `R_in`) | `14.0` | `+0.000` | `18.89%` (`34/180`) | `1.11%` / `1.37%` | `21.7` | `0.00 ms` / `0.00 ms` |
| `live_mask` (zero-recompute mask `R_in`) | `28.0` | `-1.506` | `11.11%` (`20/180`) | `0.56%` / `0.63%` | `33.0` | `0.18 ms` / — |
| `gap_replay` (crop + replay `T1_gen`, pos gap) | `36.0` | `-2.342` | `1.11%` (`2/180`) | `0.00%` / `0.00%` | `39.2` | `118.58 ms` / `53.14 ms` |
| `compact_replay` (crop + replay `T1_gen`, dense pos) | `36.5` | `-2.314` | `1.67%` (`3/180`) | `0.00%` / `0.00%` | `37.8` | `120.60 ms` / `52.54 ms` |

*\*Merged Turn-2 replay bonus diagnostic (`0fbbadc` / `4657076`, `n = 30` = `5` prompts × `6` modes):* `gap_replay` `53.14 ms` (`p50 = 50.67 ms`, `2.23×` vs. unmerged, `1/30` empty, `0/30` bleed) and `compact_replay` `52.54 ms` (`p50 = 52.47 ms`, `2.30×` vs. unmerged, `1/30` empty, `0/30` bleed). Masking `R_in` in place (`live_mask`, `0.18 ms`) removed `41%` of empty-`<EOS>` turns (`18.89% → 11.11%`), indicating that the remaining `59%` arises indirectly from `T1_gen`'s cached K/V states attending to `R_in` during Turn 1 and requires suffix replay (`gap_replay` or `compact_replay`, Sec 6 **PASS** at `≤ 2.0%`).

#### 8.3.7 Architectural Distinctions & Related Approaches (Sec 7)
The `12f` experiments distinguish three execution mechanisms on top of the same `S2` + `B1` (`E_opt`) routing backbone:
1. **Single-slot continuous re-injection (`R_in`):** Appends one continuous vector `R_in(e_{m*})` with `0` prompt text. In this repository's `0.5B` measurements, this mechanism was effective for behavioral mode steering (`90.0%–97.2%` neutral 6×6 across `12a`/`12f`, `99.0%` at `3B` in `H3b`) and tool-call format activation, but did not bind arbitrary unseen `snake_case` parameter names (`0/12` on synthetic key-swap even with `K = 8` decoupled `h23` slots). Mechanistically, this functions similarly to input-space continuous prefix or activation steering conditioned on an encoded option description.
2. **Fork 2 lazy selected-schema hydration (`v5_fork2`):** Keeps routing over `M` tools continuous (`0` menu tokens during Stage 2), then injects `R_in(e_{m*})` plus the single selected tool's parameter names (`" [PARAMS: ...]"`, `9.49` mean tokens, `O(1)` in `M`) before JSON decoding. Mechanistically, this is structurally similar to latent tool retrieval followed by single-schema prompt conditioning, differing in that selection and `NULL` abstention share the LM's calibrated `S2` representation and `R_in` handles both steering and tool-call conditioning in one checkpoint.
3. **Level 2 zero-text recursive parameter menus (`v6_level2`):** Keeps both tool selection and parameter-key selection inside `E_opt` scoring (`0.0` prompt schema tokens), with the runtime deterministically emitting `"<key>":` and `W_vocab` decoding only parameter values. Mechanistically, this combines bi-encoder option selection with runtime-enforced structural emission (related in effect to grammar- or schema-constrained JSON decoding, while choosing keys via learned continuous option scores rather than vocabulary token masks).

#### 8.3.8 Decomposed Batch-1 RTX 3080 Latency & Token Overhead (Sec 8)
All measurements below used pure eager BF16 PyTorch on an NVIDIA GeForce RTX 3080 (`max_new_tokens = 128`, `torch.cuda.synchronize()` around every stage; no `torch.compile`, CUDA graphs, or custom kernels). Decision-step stages are listed separately from full end-to-end turn completion.

| Stage / Metric (Batch-1 RTX 3080, Pure Eager BF16) | `v5_fork2` Unmerged `M=16` (`bcca555`, `n=200`) | `v5_fork2` Merged `M=16` (`0fbbadc`, `n=200`) | `v5_fork2` Merged `M=80` (`0fbbadc`, `n=200`) | `v6_level2` Merged `M=16` (`2540da3`, `n=100`) | `12e H2 P-LoRA` `M=16` (`e5b0371`, `n=200`)* |
|---|---|---|---|---|---|
| **Hydrated / Menu Prompt Tokens** | `9.49` (`-97.64%`) | `9.49` (`-97.64%`) | `9.43` (`-97.66%`) | `0.0` (`-100.0%`) | `402.58` |
| **Stage 1: Cold `E_opt` Encoding** | `84.60 ms` (p50 `82.06`) | `55.23 ms` (`opt`-fused; ref `68.59`) | `78.41 ms` (`opt`-fused; ref `87.26`) | — *(precomputed)* | — |
| **Stage 2: Warm Prefill + L1 Routing** | `103.34 ms` (p50 `102.24`) | `44.05 ms` (p50 `41.86`) | `45.48 ms` (p50 `44.31`) | `54.58 ms` (p50 `53.01`) | `348.58 ms` *(decision)* |
| **Stage 3 / 3a: Hydration or L2 Menu+Key Prefills** | `108.52 ms` (p50 `105.97`) | `49.08 ms` (p50 `47.06`) | `50.88 ms` (p50 `48.59`) | `242.73 ms` (`2.04` hops) | `72.30 ms` *(prefill only)* |
| **Stage 2 + 3 Combined (Warm Decision + Hydration)** | `211.86 ms` (p50 `210.52`) | `93.13 ms` (p50 `90.65`) | `96.36 ms` (p50 `93.60`) | `297.31 ms` *(S2 + S3a)* | `348.58 ms` *(decision)* |
| **Stage 4a / 3b: Greedy JSON / Value Decode** | `2,105.50 ms` (`20.5` tok, `102.71 ms/tok`) | `874.48 ms` (`20.5` tok, `42.66 ms/tok`) | `897.88 ms` (`20.4` tok, `44.00 ms/tok`) | `740.74 ms` (`13.99` val tok, `52.95 ms/tok`) | — |
| **Stage 4b: Strict JSON + $T \subseteq C$ Validation** | `0.117 ms` | `0.112 ms` | `0.116 ms` | `0.058 ms` | — |
| **Warm Full End-to-End Turn (All Warm Stages)** | `2,317.48 ms` (p50 `2,040.43`) | `967.72 ms` (p50 `872.48`) | `994.36 ms` (p50 `923.83`) | `1,038.10 ms` (p50 `904.21`) | — |
| **Peak VRAM (`MiB`)** | `1,121.9` | `995.4` *(serving-only)* / `2,028.1` *(dual)* | `1,050.1` *(serving-only)* | `2,008.2`† | `1,061.7` |

*\*`P-LoRA` timing covers only decision-token generation (`4.76` mean tokens), not full JSON argument generation. †In `eval_12f_v6_level2.py`, `main()` retained a reference to the unmerged `model` during Sec 8, so logged peak VRAM (`2,008.2 MiB`) includes both trunks rather than serving-only state.*

- **Work Order 3A pre-registered verdicts (`586f4a3` / `0fbbadc` / `4657076`, 0/2 PASS):**
  - **Gate 1 (Parity — FAIL):** `E_opt` isolation passed (`n = 80` default interfaces: `cos_mean = 0.999962`, `cos_min = 0.999901`, `max |W_opt_L0..17 - W_base| = 0.0`, `0` residual `DualLoRALinear` modules), Stage 2 `q_t` (`0.999904`) and Stage 2/3 S2 vocab logits (`0.999998` / `0.999995`) passed, `M=16` Top-1 and post-hydration first token matched `32/32`, and all `8` quality metrics across `400` turns (`200` at `M=16`, `200` at `M=80`) matched unmerged `bcca555` with exact `+0.00 pp` delta. Two strict BF16 numerical lines missed: Stage 3 post-hydration `q_t cos_mean = 0.999446` (`< 0.9999`) and `M=16` option score `max |s_merged - s_unmerged| = 0.2078` (`> 0.05`), consistent with 7-bit BF16 mantissa rounding of fused weights across 24 layers multiplied by Qwen2.5's last-layer hidden-state norm.
  - **Gate 2 (Merged Latency — FAIL):** Merging `ctx-LoRA` into plain `nn.Linear` projections reduced every forward pass by `2.21×–2.41×` (bringing `M=16` warm decision+hydration from `211.86 ms` to `93.13 ms`, below Audit 3's earlier `≤ 100.0 ms` threshold, and cutting serving-only VRAM to `995.4 MiB` at `M=16` / `1,050.1 MiB` at `M=80`), while missing Work Order 3A's stricter `≤ 60.0 ms` (`M=16`), `≤ 65.0 ms` (`M=80`), `≤ 25.0 ms/tok`, and `≤ 600.0 ms` E2E thresholds. Plain eager `nn.Linear` `Qwen2.5-0.5B` remained pinned at a flat `~43 ms/pass` floor across `1`-token decode (`42.66 ms`), `10`-slot hydration (`49.08 ms`), and `56`-token prefill (`44.05 ms`), indicating host/Python eager kernel-launch overhead across 24 layers.

---

## 9. Scope & Known Limitations (`v1.1` Status)

The `v1.1` (`12f`) measurements do **not** establish the following:
1. **Scale and seed replication:** All `12f` runs (`v5_fork2`, `v6_level2`, and exploratory probes) are single-seed (`seed = 0`) on `Qwen/Qwen2.5-0.5B`. Three-seed reproducibility (`H4`) and `SmolLM3-3B` replication (`H3`) have not yet been run for `12f`.
2. **Multi-turn tool loops and mid-generation dispatch:** Tool evaluations test single-turn dispatch only. Multi-turn tool-return observation loops, mid-generation or post-reasoning dispatch, and training-time Turn-2 KV-cache hygiene have not been trained or evaluated.
3. **Value semantics, nested schemas, and execution environments:** Tool grading checks valid no-duplicate-key JSON, $T \subseteq C$, exact key match, and key F1 on flat parameter schemas. Nested object schemas, strict value/type/unit correctness, and mock-executor state verification are not yet graded (both remaining `v6_level2` value errors occurred on coordinate/nested parameter values).
4. **Compositional multi-axis steering:** Zero-shot compositional steering across simultaneous mode pairs remains unaddressed (`0.0%` joint pass rate in `12a`).
5. **Large-menu / adversarial NULL separation & `v6_level2` Level-1 calibration:** Under frozen logits, Uniform `M=80` and Adversarial `M=16` deleted-tool NULL discrimination plateaued near `~0.83` AUROC (`Sec 4` FAIL). In `v6_level2`, single-cue `dev` midpoint `tau_steer*` selection and unconstrained-recall `tau_tool*` selection caused `15/17` `NUMBERED_STEPS` and `7/100` `tool_pos` abstentions (`Gate 3` FAIL).
6. **Inference runtime:** All Sec 8 timings are pure eager BF16 PyTorch (`~43 ms/pass` host dispatch floor for plain `nn.Linear` `Qwen2.5-0.5B`). CUDA graphs, `torch.compile`, and C++ serving runtimes have not been benchmarked in this repository.
