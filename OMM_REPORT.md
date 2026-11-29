# Open-Menu Model (OMM) — Experimental Report (09–12e)

> The documentation, tables, and experimental summaries below this line were organized and written by an AI from the repository's raw experiment logs and JSON outputs.

**Repository:** `Techburst36/Decisions-Open-Menu-Models` · **Release Anchor:** `a7d6ff3` (`2026-11-28`) · **Scope:** Experiments `09_disjoint_menu` through `12e_hardening` and Post-Hoc Eval-Only Diagnostics

---

## Summary of Recorded Findings

This report summarizes experiments `09_disjoint_menu` through `12e_hardening`, spanning 5.3M-parameter scratch transformers on TinyStories, **Qwen2.5-0.5B** (`494M`, 3 Stage-2 seeds), and **SmolLM3-3B-Base** (`3.08B`, 6.22× parameter scale, GQA+NoPE).

**Pre-registered outcomes that met their thresholds:**
- **Stage-1 `S2` sigmoid conversion (`12c`, `12a P1_multi`, `H3a`):** Replacing softmax with independent sigmoids over frozen `W_vocab` and a ridge-initialized linear context bias `b(q_t)` recorded `2.7243 ± 0.0012` WT103 NLL vs. `2.7093` for matched Softmax LoRA (`1.0055×`, `+0.0150` nats, 3 seeds), lower OOD NLL than Softmax LoRA (`0.958×` TinyStories, `0.990×` HellaSwag+ARC), `E[Σ_v p_v]` in `[0.99, 1.00]`, Uniform variable-`K` drift `0.40–0.60 pp`, and Hard-Ban `NULL` AUROC `0.985–0.996`.
- **Prompt overhead & batch-1 decision latency (`H2`):** On 16-tool menus, `OMM 12a` used `0.0` menu prompt tokens vs. `402.6` for `P-LoRA` (`-100.0%`) and `55.2` vs. `457.8` total prompt tokens (`-87.94%`), with `73.8 ms (cached menu)` mean batch-1 decision latency vs. `348.6 ms` for `P-LoRA` (`4.72×` faster; `136.4 ms` cold 16-tool encode).
- **Unseen-tool selection (`12a`, `H3b`, `H4`):** Across 94 held-out Glaive tools with exact `0.0` menu-order difference, 16-way unseen Top-1 was `91.6% ± 2.5%` on Qwen2.5-0.5B (3 seeds, AUROC `0.9891`, Prose NULL AUROC `0.9920`, Deleted-Tool NULL AUROC `0.8732`, valid JSON `95.0%`) and `85.7%` on SmolLM3-3B (`99.5%` valid JSON, `77.9%` param-key hit).
- **Silent behavioral steering (`12a`, `H3b`, `H4`):** With `0` text steering cues and unseen mode descriptions across 6 modes (600 rollouts/seed), diagonal verifier pass rate was `95.8% ± 1.8%` on Qwen2.5-0.5B (3 seeds, `0.39%` off-diagonal, max control `1.22%`, post-`R_in` `E[Σp] = 0.9812`) and `99.0%` on SmolLM3-3B (`5/6` modes at `100%`, `0.0%` off-diagonal, `0.0%` across all 3 causality controls, post-`R_in` `E[Σp] = 0.9982`).

**Pre-registered outcomes that did not meet their thresholds:**
- **End-to-end autonomous execution (`M4` in `12a`, `H1`, `H3b`, `H4`):** Autonomous Select → Re-Inject → Generate across 300 mixed turns recorded `66.3% ± 3.2%` raw (`66.7% ± 3.8%` H1 best; seed 0 `69.3%` raw / `70.7%` H1 VarA, threshold `≥ 75%`) on Qwen2.5-0.5B and `68.3%` raw / `68.0%` H1 (threshold `≥ 70%`) on SmolLM3-3B, lower than `P-LoRA` (`81.0%`). Logged breakdowns show a `-3.20` logit seen-vs-unseen tool shift (`H1`) and lower cued-steering joint success than routing accuracy (`97%` routing vs. `58%` joint on 3B; `97%` vs. `45%` on 0.5B seed `2027`).
- **`H2` Deleted-Tool `NULL` gate:** Failed the pre-registered criterion `OMM Deleted-Tool NULL accuracy > P-Zero` (`79.8%` raw and `67.2%` H1 `< 81.7%` for `P-Zero`; logged `P-Zero` positive-query abstain rate was `76.0%` and step-0 Deleted-Tool AUROC was `0.5002` vs. OMM `0.8539`).
- **Post-hoc eval-only diagnostics (non-preregistered):** Scaling unseen tool menus from `M = 16` to `M = 94` recorded `83.4%` (0.5B) and `69.4%` (3B) Top-1, `Σp > 1` on `17.6%–24.9%` of positive queries, and higher Deleted-Tool AUROC under `1 - max p` and `Π(1 - p)` than `clip(1 - Σp)`. In Turn-2 continuations, leaving `R_in` in Turn 1's KV cache recorded `+0.33 pp` (0.5B) and `-2.67 pp` (3B) Turn-2 mode-fire delta vs. evicted `R_in`, alongside `+18.33 pp` (0.5B) and `+22.67 pp` (3B) empty Turn-2 (`<EOS>`) rates (`0.0%` and `1.0%` when the `R_in` KV slot was omitted).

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
- **Arm 2 (Evicted `R_in` / text-only):** `[T1_prompt, T1_gen, "\n\n", T2_prompt]`
- **Arm 3 (Fresh Neutral):** `[T2_prompt]`

| Model (T1 Pass / Off-Mode Bleed) | Metric (Overall, `n=300`) | Arm 1 (Resident `R_in`) | Arm 2 (Evicted `R_in`) | Arm 3 (Fresh Neutral) | Delta (`A1 - A2`) |
|---|---|---|---|---|---|
| **`12a` Qwen2.5-0.5B** (`97.7%` / `0.0%`) | Turn-2 Target Mode Fire (all / non-empty) | `0.3%` / `0.4%` | `0.0%` / `0.0%` | `0.3%` / `0.3%` | `+0.33 pp` |
| | Empty-`<EOS>` Turn-2 Rate | `18.3%` *(BULLET `54%`, NUM `50%`)* | `0.0%` | `0.0%` | `+18.33 pp` |
| | Mean Turn-2 Length (tokens) | `30.1` *(BULLET `8.1`, NUM `9.4`)* | `52.2` *(BULLET `64.0`, NUM `64.2`)* | `35.4` | `-22.1 tok` |
| **`H3b` SmolLM3-3B** (`98.3%` / `0.0%`) | Turn-2 Target Mode Fire (all / non-empty) | `0.0%` / `0.0%` | `2.7%` / `2.7%` *(FR `14%`, BULLET `2%`)* | `0.0%` / `0.0%` | `-2.67 pp` |
| | Empty-`<EOS>` Turn-2 Rate | `23.7%` *(NUM `42%`, BULLET `38%`, UP `32%`)* | `1.0%` | `0.0%` | `+22.67 pp` |
| | Mean Turn-2 Length (tokens) | `27.2` *(BULLET `15.3`, NUM `16.3`)* | `55.8` *(BULLET `57.9`, NUM `56.3`)* | `35.1` | `-28.6 tok` |

**Observations:** Under Arm 1 (resident `R_in`), Turn-2 target-mode fire rate was `0.3%` (0.5B) and `0.0%` (3B), vs. `0.0%` (0.5B) and `2.7%` (3B; `14.0%` on `FRENCH_SWITCH`, `0.0%` across the 43 non-empty Arm-1 `FRENCH_SWITCH` rollouts) under Arm 2. Empty Turn-2 (`<EOS>`) outputs occurred on `18.3%` (0.5B) and `23.7%` (3B) of Arm-1 rollouts, vs. `0.0%` (0.5B) and `1.0%` (3B) when the `R_in` KV slot was omitted in Arm 2 (`52.2` / `55.8` mean tokens vs. `30.1` / `27.2`).

---

## 7. Limitations & Open Problems

Seven open limitations identified from the logged `09`–`12e` data, paired with candidate modifications and measurable evaluation criteria:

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
   *Candidate test:* Evict the single `R_in` KV slot at turn boundaries (observed `0.0%–1.0%` empty Turn-2 rate in Arm 2) and include multi-turn neutral-continuation episodes during Stage-2 training. *Measurable target:* `≤ 1.0%` empty Turn-2 rate and `≤ 2.0%` Turn-2 mode fire under both resident and evicted KV states.

7. **Model Scale, Instruction-Tuned Backbones, and Multi-Turn Tool Loops:** Current data covers base models up to `3.08B`, single-turn tool calls without tool-output observation turns, 6 programmatically verifiable modes, and `M ≤ 94` tools.  
   *Candidate test:* Replicate the two-stage procedure on a `7B–8B` instruction-tuned model with multi-turn tool-return feedback and retrieval-backed `M = 1,000` registries, compared directly against `P-LoRA` on M4 joint success and decision latency. *Measurable target:* Match or exceed `P-LoRA` M4 joint success while keeping `0` menu prompt tokens and `≥ 4×` batch-1 decision speedup.
