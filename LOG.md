# Log

One entry per run. Write the **question** and the **metric + threshold** before
running; fill in **result** and **verdict** after. Never edit a threshold after
seeing results — add a new entry instead.

Template:

```
## YYYY-MM-DD  <experiment> <short name>
Question:
Config:     (command line, commit)
Metric:     (what decides it, and the threshold, written BEFORE running)
Result:
Verdict:    pass / fail / inconclusive — and what changes next
```

---

## 2026-11-17  00_menu_oracle  sanity runs (Claude's workspace, sample data)
Question:  Does the oracle script behave, and what do rough numbers look like?
Config:    menu_oracle.py v3, K=1/8/16, span 8, context 16
Metric:    sanity: text already in store must give ~100% hits, ~8 tok/dec
Result:
- in-store sanity: 98% hit, 7.8 tok/dec
- templated toy stories (generated): 4.7 tok/dec (cost 0), 3.9 (cost 1)
- 5M tokens mixed Python stdlib, held-out files, K=16:
  store only 1.73 / 1.13 (cost 0 / 1); store + in-document index 2.08 / 1.43
- menu build ~200 us per decision in Python
Verdict:   script trustworthy. Real runs on TinyStories and one personal repo still to do.

## 2026-11-17  01_unified_menu  smoke test (Claude's workspace, CPU)
Question:  Does prep -> train -> eval run end to end for both modes?
Config:    toy templated stories, d=64, 2 layers, 0.1M params, 1500 steps, seq 64
Metric:    runs without error; menu model's tokens/step > 1
Result:    lm: val 0.272, 1.00 tok/step, 110 err/1k.  menu: val 0.385, 2.71 tok/step, 150 err/1k
           (oracle 5.86). Two fixes were needed: candidate-encoder init (option logits
           started ~100x too large and wrecked the LM), and pooling probability per
           prefix in the decision rule (argmax over options gave 27% step accuracy).
Verdict:   pipeline works. Not evidence at this size.

## 2026-11-17  01_unified_menu  first real run (lm5m vs menu5m)
Question:  C2 + C3 on TinyStories at 5.4M params, 20k steps, defaults.
Config:    prep.py --download; train.py --mode lm / --mode menu (--judge roneneldan/TinyStories-33M)
Metric (revised before running, after the TinyStories oracle ceiling of ~1.4 at K=8):
- C2 passes if tokens_per_step >= 0.75 x oracle on the same menus, with errors_per_1k no more than 1.2x lm's
- C3 passes if val_lm_loss within +5% of lm's and judge_ppl no worse
- Flag lazy copying if gen_repeated_4gram_share > 2x lm's
Result:    3080, 20k steps, ~10 min each.
           lm:   val 1.603, 1.00 tok/step, 385 err/1k, judge ppl 5.05, rep4 0.026
           menu: val 2.107 (+31%), 1.11 tok/step (0.73x oracle 1.51), 501 err/1k (1.30x), judge ppl 7.73, rep4 0.022
Verdict:   C2 fail, C3 fail. No lazy copying.
Diagnosis: objective conflict, not yet evidence against the claims. At copy positions the unified softmax
           treats the correct next token as a negative (the longer option is the target), and option
           gradients also reach the shared embeddings (tied to the output layer) and the trunk. The menu
           loss fought the LM loss on shared weights; the LM came out much worse, and everything downstream
           inherited it.

## 2026-11-17  01_unified_menu  fix: isolated option head (toy smoke test, CPU)
Change:    --isolate: option head reads LM features (detached) and can't change any LM weight;
           it gets its own residual MLPs (~0.6M params at d=256). Walk sweeps --accept.
Result:    toy, 1.5k steps: lm val 0.2536, 1.00 tok/step, 105 err/1k
           isolated menu val 0.2554; accept 0.3/0.5/0.7 -> 2.69/2.77/2.60 tok/step at 152/117/106 err/1k
Verdict:   LM preserved; at accept 0.7 same error rate as lm with 2.6x fewer decisions. Run on TinyStories.

## (pre-registered)  01_unified_menu  run 2: isolated head on TinyStories
Config:    lm5m_v2 (lm, rerun with the same code for matched init) vs menu5m_iso (--isolate), --accept 0.5,0.7,0.9
Metric:    same as run 1. Primary threshold accept = 0.7; other values reported, not used for pass/fail.
           C3 here = generation quality (judge ppl, rep4), since the LM is untouched by construction.
Result:
Verdict:
