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

## (DRAFT — confirm or change BEFORE running)  01_unified_menu  first real run
Question:  C2 + C3 on TinyStories at 5.4M params, 20k steps, defaults.
Config:    prep.py --download; train.py --mode lm / --mode menu (--judge roneneldan/TinyStories-33M)
Metric (proposed):
- C2 passes if menu tokens_per_step >= 2.0 with errors_per_1k_tokens no more than 1.2x the lm run's
- C3 passes if menu judge_ppl <= lm judge_ppl and val_lm_loss is within +5% of lm's
- Flag lazy copying if gen_repeated_4gram_share is more than 2x lm's
Result:
Verdict:
