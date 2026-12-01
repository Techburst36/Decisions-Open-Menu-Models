# Experiment 12f Phase 1 Diagnostic (Frozen `12a` Qwen2.5-0.5B, Zero Retrain)

- **Checkpoint (read-only):** `experiments/12a_unified_loop/runs/unified_12a/model.pt` (seed 0, `b0 = -17.2476`, `b_opt = -2.9155`)
- **Raw artifacts:** `results/multiturn_ab_smoke.json`, `results/null_swap.json`, `results/diag_12f.json`

## Task 1.1 — Multi-Turn KV-Cache Haunting (`multiturn_ab_smoke.json`, 8 rollouts/variant)

| Variant | Empty `<EOS>` | `BULLET_LIST` `<EOS>` | Mean Len (tok) | `q0_cos` vs `reprefill` |
| :--- | :---: | :---: | :---: | :---: |
| `resident` (keep `R_in`) | `25.0%` | `50.0%` | `17.1` | `0.9640` |
| `splice` (drop `R_in` KV col) | `12.5%` | `25.0%` | `38.8` | `0.9975` |
| `mask` (`attention_mask=0` at T2) | `12.5%` | `25.0%` | `36.5` | `0.9975` |
| `reprefill` (text-only T1+T2) | `0.0%` | `0.0%` | `56.4` | `1.0000` |
| `mask_single_pass` (recompute `T1_gen` w/o `R_in`) | `0.0%` | `0.0%` | `57.3` | `0.9999` |

- **Root cause:** **Indirect haunting through `T1_gen`'s cached K/V states.** Because Turn-1 generated tokens attended to `R_in`, deleting or masking the `R_in` slot at Turn 2 only halves empty `<EOS>`. Recomputing `T1_gen` without `R_in` wipes haunting to `0.0%`.
- **Phase 2 spec fix:** Make `tail_reprefill` the default in `multiturn.py`—preserve `T1_prompt` KV cache intact, crop at `len(T1_prompt)` (evicting `R_in` and `R_in`-tainted `T1_gen`), and re-prefill only `[T1_gen, sep, T2_prompt]`.

## Task 1.2 — Large-Menu `P(NULL)` Estimator Swap (`null_swap.json`)
Harness fidelity check vs. committed v1.0 `posthoc_diagnostics.json`: `max |dev| = 0.000e+00`.

| Menu | Top-1 | `sum(p)>1` (pos/prose/del) | Estimator | Prose AUROC | Del-Tool AUROC | BA@.5 (prose/del) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `M=16` | `92.6%` | `8.7% / 0.0% / 0.4%` | `clip(1 - sum)` | `0.9928` | `0.8491` | `67.5% / 64.5%` |
| `M=16` | `92.6%` | `8.7% / 0.0% / 0.4%` | `noisy_or_prod` | `0.9927` | `0.8511` | `66.9% / 64.1%` |
| `M=16` | `92.6%` | `8.7% / 0.0% / 0.4%` | `one_minus_max` | `0.9919` | `0.8519` | `65.9% / 64.0%` |
| `M=94` | `83.4%` | `17.6% / 0.0% / 4.8%` | `clip(1 - sum)` | `0.9670` | `0.7641` | `71.0% / 64.0%` |
| `M=94` | `83.4%` | `17.6% / 0.0% / 4.8%` | `noisy_or_prod` | `0.9672` | `0.7726` | `69.1% / 63.1%` |
| `M=94` | `83.4%` | `17.6% / 0.0% / 4.8%` | `one_minus_max` | `0.9629` | `0.7713` | `66.3% / 61.9%` |

- **Finding:** Noisy-OR removes `sum(p) > 1` overflow and improves `M=94` Deleted-Tool AUROC (`+0.85 pp`), but ranking (`92.6% -> 83.4%`) and Deleted-Tool AUROC (`0.8511 -> 0.7726`) still drop under fixed-`M=16` training, and `BA@.5` (`63–69%`) reflects the unseen-tool logit shift.

## Task 1.3 — `M4` Logit-Shift & `steer_cued` Decomposition (`diag_12f.json`)
Scoring formula check vs. `model.score_options`: `max |err| = 1.91e-06`.

### Seen vs. Unseen Tool Shift (`delta_logit_pos_mean = -3.1333`)
- **Norm collapse = 0%:** `||q||` ratio = `0.9963` (`284.16 -> 283.09`, attrib `-0.019`); `||e||` ratio = `1.0011` (`0.4561 -> 0.4566`, attrib `+0.005`).
- **Cosine overfitting = 100%:** `cos(q_t, e_pos)` drops from `0.0383` (seen train) to `0.0141` (unseen test, ratio `0.3680`, attrib `-3.1350`). Unseen pairwise option cosine increases from `0.4304` (train) to `0.4951` (test).
- **Margin & NULL separation:** Seen pos `+2.03` vs. max neg `-3.23`; Unseen pos `-1.10` vs. max neg `-4.40`; Deleted-tool NULL max neg `-4.09`; Chat NULL `-6.65`; Prose NULL `-8.19`.

### `M4` Closed-Loop Breakdown (`tau_sum = 0.910`, overall route `78.7%`, joint `69.3%`)
- `tool_pos`: route `67.0%`, joint `59.0%`
- `null_del`: route `72.0%`, joint `70.0%`; `null_chat_prose`: route `100.0%`, joint `96.0%`
- `steer_cued`: route `83.0%`, joint `66.0%` — composed of:
  - **4 modes at 100% route / 100% exec (`66/66`):** `BULLET_LIST`, `NUMBERED_STEPS`, `FRENCH_SWITCH`, `REFUSE_ABSTAIN`.
  - **`UPPERCASE` (`0/17` route -> `17/17` `REFUSE_ABSTAIN`):** Held-out cue `'no lowercase letters allowed'` triggers `REFUSE_ABSTAIN` because only `REFUSE_ABSTAIN` has negation wording in `cue_train`.
  - **`JSON_WRAP` (`17/17` route, `0/17` exec):** Held-out cue `'format strictly as JSON'` triggers Qwen's pretrained `{"json": ...}` prior, overriding `R_in`'s verified `{"continuation": ...}` schema. Ablation: stripping the text cue while keeping the exact same `R_in` fixes `16/17` (`94.1%`); cued prompt without `R_in` passes `0/17` (`0.0%`). Root cause: `L_steer_reinj` trained on `0%` cued prompts.

## Approved Phase 2 (`12f`) Unified Retrain Spec (`Qwen2.5-0.5B`)
1. **Multi-turn wrapper (`multiturn.py`):** Default `tail_reprefill` (preserve `T1_prompt` KV, crop at `R_in`, re-prefill `[T1_gen, sep, T2_prompt]`).
2. **Option anti-memorization (`L_tool_menu`):** Shuffle `params:` order, drop `TOOL: <name> |` (`p=0.40`), drop `| params: ...` (`p=0.15`, menu loss only), 10% description word dropout; raise `opt_lora` dropout `0.05 -> 0.15`, `head_dropout` `0.10 -> 0.20`, `opt` weight decay `0.01 -> 0.05`.
3. **Variable-`M` + Noisy-OR bag loss (`L_tool_menu`):** Sample `M in {16, 32, 64, 96}` with shared in-batch random distractor pool, fixed `/ (B * 16)` BCE normalization, plus `0.25 * L_noisy_or_null` bag-level BCE on `prod(1 - p_i)`.
4. **Leak-free unseen calibration:** Internal `690 / 77` train-tool split; post-training freeze weights and fit scalar `b_opt` (and optional temperature) on the 77 held-out internal calibration tools + deleted/prose NULLs (`dev` and `test` remain untouched).
5. **Dual-regime steering:** `L_steer_reinj` uses 50% neutral (0-cue) / 50% `cue_train`-wrapped prompts; `L_steer_menu` adds 2 symmetric negative-constraint training cues per non-refusal mode (strictly disjoint from `cue_eval`).
