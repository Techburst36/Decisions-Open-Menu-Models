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
Result:    lm5m_v2: val 1.5980, 387 err/1k, judge 5.03, rep4 0.020
           menu5m_iso: val 1.6003 (+0.1%); accept 0.5/0.7/0.9 -> 1.103/1.075/1.039 tok/step at
           421/404/397 err/1k; oracle 1.518; judge 5.14 (+2%); rep4 0.022
Verdict:   at 0.7: C2 FAIL on speed (0.71x ceiling, captures 14% of the available gain), pass on
           errors (1.04x). C3: LM preserved (pass); judge +2% fails "no worse" strictly, likely noise.
           Isolated head is safe but timid: its menu loss plateaued ~2.0 (vs ~1.0 when it could shape
           features in run 1). Next: is the gap the cheap head or the 5M model's knowledge?

## 2026-11-17  01_unified_menu  verify.py (LM verifies candidates, speculative-decoding style)
Question:  How much of the menu gain does the trained LM itself agree with? Upper bound for any head
           built on this LM. Output is exactly greedy LM text, so quality is fixed.
Scoring:   correct prefix of a wrong emission is credited (as in speculative decoding). The same
           "credit" metrics were added to train.py's walk (credit_tokens_per_pick) for comparison;
           the pre-registered tokens_per_step is unchanged.
Toy check: verify 5.38 tok/step at 113 err/1k (LM 105), ceiling 6.26 -> 86% of the gain;
           cheap head 2.6-2.8 on the same data. On toy, the head is the bottleneck.
Metric (set before running on TinyStories):
           if verify captures >= 50% of the gain (tok/step >= 1 + 0.5 x (oracle - 1)) at LM error rate,
           the knowledge is there -> invest in a better head. If < 25%, the 5M LM doesn't know enough.
Result:    train loss small ~0.43, large ~0.42 (near identical). 30 clues, 1000 puzzles:
           small: iterative 56.1%, repair 82.0% (13 passes), check 1/16/64 = 21.9/86.8/99.0%, vote 64 = 47.4%
           large: iterative 58.5%, repair 85.9% (66 passes), check 64 = 98.4% (3061 passes), vote 64 = 44.3%
Verdict:   split (after DeepSeek's review, C4 is two claims):
           C4a selection (sample + rule check): PASS (small 86.8% at 144 passes >= large's best 85.9%;
           99.0% at 576, still climbing). This is best-of-N with an exact verifier; GPU-friendly, not FPGA-specific.
           C4b refinement (repair): NOT YET (small 82.0% < large 85.9%). Vote fails (47%).
           Caveats: large barely beats small per solve (+2-4 points), so the size comparison is weak;
           temp 1.0 sampling is noisy (22% per sample).

## (pre-registered)  01_unified_menu  code run
Question:  Same pipeline on code, the domain C1 favoured. A small model writing YOUR code with your repo
           as its store: it trains on library code only and reaches CORE only through the store.
Config:    prep.py --out data/code --lib ~/CORE/venv/lib/python3.10/site-packages
           --own ~/CORE --own-exclude /venv/ /runs/ /discarded/ /from_clone/ __pycache__
           (code tokenizer: identifiers split into parts); train.py --mode lm; verify.py; distill.py
Metric:    verify passes if tok/step >= 1 + 0.5 x (oracle - 1) at LM error rate (same as prose)
           distill passes if, at tau 0.7, tok/step >= 1.25 with err/1k <= 1.1x LM's (same as prose)
           Also record: oracle on the same menus, and compare every number with the TinyStories run.
Result:    prep: 8,522 library files (125 MB); CORE 101 files -> 91 store / 10 held out; store 5.27M
           tokens (264k own); unk train 3.9%, val 7.2% (above the 5% flag: CORE names unseen in libraries)
           lm: val 2.904 (train ~1.2; val bottomed 2.871 near step 11k = library->CORE domain gap), 490 err/1k
           oracle on the same menus: 2.834 tok/step (TinyStories 1.52)
           verify: 1.705 tok/step at 490.6 err/1k, mean emission 2.30; pass line 1 + 0.5 x 1.834 = 1.917
           distill (lm target), tau 0.5/0.7/0.9: 1.300/1.225/1.134 at 488/489/490 err/1k, fidelity .79/.86/.93
Verdict:   verify FAIL (1.705 < 1.917), distill FAIL (1.225 < 1.25; errors pass). C1 strong for own code.
Diagnosis: the store knows more than the LM here: the menus contain the true continuation often
           (oracle 2.83), but the LM, trained on libraries, disagrees with it, so every LM-anchored method
           (verify, lm-distill) throws correct store text away. Evidence: at tau 0.5 the head overrides the
           LM on 21% of emitted tokens with no loss in accuracy vs the real text.

## (pre-registered)  01_unified_menu  code: distill --target truth
Change:    head trained on whether candidates match the REAL text (labels free from the data), and may
           override the LM's own next token. Toy check: 2.82 tok/step at 102 err/1k (LM 105) at tau 0.7.
Metric:    at tau 0.7: tok/step >= 1.25 with err/1k <= 539 (1.1x LM's 490).
           Quality signal: err/1k BELOW 490 means the store made the 5M model more accurate (C3-type win).
Result:
Verdict:

## (pre-registered)  01_unified_menu  code: head2 (iteration 1 of the 2-iteration budget)
Change:    candidates carry provenance signals (context match length, source: same file / own repo /
           library, share, count); head trained on own-repo positions (leave-one-file-out) + library chunks.
           Plus a no-learning baseline: emit the top candidate whole if its match length >= m0.
Config:    python head2.py --run runs/code_lm      (train-on both, signals on)
Metric:    head at tau 0.7: tok/step >= 1.25 with err/1k <= 539 (1.1x LM's 490). Same line as before.
           Baseline is diagnostic only: if it beats the head, the head is still missing something.
Result:
Verdict:

## 2026-11-18  01_unified_menu  code robustness: prep --seed 1
Result:    LM 507 err/1k. head tau 0.7: 1.260 tok/step at 452 (pass, barely). baseline m4 all 1.557 at 474,
           own+self 1.489 at 452.
Verdict:   replicates in direction (fewer errors than the LM on both splits: -22% and -11%; >1 tok/step),
           not in size (split 0 was favourable). With 10 held-out files, the split dominates the result.

## (pre-registered)  01_unified_menu  code: 5-fold cross-validation (run_cv.sh)
Setup:     one LM (runs/code_lm, library code only) shared by all folds; each fold holds out a fifth of
           your files, the rest is the store; every held-out file walked (first 1500 tokens each).
Metric:    mean over folds, head at tau 0.7: tok/step >= 1.25 with err/1k <= 1.1x LM (same line as before).
           C3 (store makes the model more accurate on your code): head AND baseline errors below the LM's
           in at least 4 of 5 folds.
           Near-copy test: if the least-covered third of files shows no error reduction vs the LM, the
           gain comes mostly from near-copies; report the coverage correlation either way.
Result:
Verdict:

## 2026-11-18  01_unified_menu  code: 5-fold cross-validation
Result:    LM 515+-10 err/1k. rule (match >= 4, repo + same file) 1.640+-0.080 tok/step at 411+-23 (-20.2%).
           head tau 0.7 1.438+-0.051 at 412+-20 (-20.1%). Errors below LM in 5/5 folds (both).
           most covered third: rule 2.36 tok/step, 277 err (LM 509) | least covered: 1.34, 504 (LM 530).
           corr(coverage, rule error reduction) = +0.92
Verdict:   C2 PASS, C3 PASS. Gains mostly near-copies; on low-overlap files small but present (-5%).
           The no-learning rule beats the head: the decider can be a rule. Written up in the results doc.

## (pre-registered)  02_search  Sudoku, small (4.8M) vs large (25M)
Question:  C4: do extra test-time decisions let the small model match the large one at equal compute?
Config:    sudoku.py train --size small / large (20k steps, batch 256); eval at 30 clues, 1000 puzzles,
           N = 1..64 samples, repair up to 20 rounds. Compute in small-model passes (large pass = 5).
Metric:    C4 passes on Sudoku if, at some equal-compute level <= 640 small passes, the small model's best
           accuracy >= the large model's best. Reported separately without a checker (vote, repair) and
           with (check). Fails if the small model is below the large at every equal-compute level.
           Also report: does small-model accuracy still climb between N=16 and N=64 (slope), or flatten?
Result:
Verdict:

## (pre-registered)  02_search  Sudoku diagnostics + C4b refinement sweep
Change:    repair-depth sweep (5/10/20/50/100 rounds), plus randomized repair (refills sampled at temp 0.7).
           Comparison split into three method families: no rule knowledge / + refinement / + selection.
Toy check: 0.1M model, 45 clues: deterministic repair stuck at 75.5% at every depth (it loops);
           randomized repair 99.5% at ~11 passes; 8 checked samples 92% at 72 passes.
Metrics, set before running:
  Testbed validity (--clues 25): size comparisons on this task are meaningful only if the large model's
           iterative solve beats the small model's by >= 10 points. Otherwise Sudoku is too easy for C4's
           size question and the size claim needs a harder testbed (the C4a/C4b mechanisms still stand).
  C4b (30 clues): PASS if the small model's best refinement (any repair arm, depth <= 100) >= the large
           model's best refinement at equal or lower compute. Report whether accuracy still climbs 20 -> 100.
  Temp 0.5: diagnostic only (sampling efficiency for C4a), no pass/fail.
Result:    testbed (25 clues): iterative small 32.7% / large 34.6% (+1.9).
           C4b (30 clues), small: det repair 80.7/81.3/82.0/82.3/82.3% at depth 5/10/20/50/100 (stuck);
             rand-repair 86.7/89.6/91.9/93.3/93.5% at 10.1-17.0 passes. Large: rand-repair best 95.5% at 67 passes.
           25 clues: small rand-repair 89.7% at 23 passes (det 66.7%); large 92.2% at 112.
           temp 0.5 (30 clues): small per-sample 34.3% (vs 20.5%); check16 90.7%; check32 97.0%; vote64 58.2%.
Verdict:   testbed validity FAIL (+1.9 < 10): Sudoku is search-bound; it can't test the size half of C4.
           C4b PASS at equal compute (small 93.5% at 17 passes; large can't finish one solve at that budget),
           but saturating: +1.6 points from 20 to 100 rounds, and the large model reaches 95.5% at ~4x compute.
           Randomness is what makes refinement work (deterministic repair loops at 82%).
           Refinement is the most compute-efficient arm; selection reaches the top (98.5% at 576 passes).

## (pre-registered)  02_search  arithmetic: multi-digit multiplication (arith.py)
Question:  The size half of C4, on a task where parameters should matter.
Design:    masked digit prediction of a*b (least significant digit first); small 4.8M vs large 25M, 20k steps.
           An exact checker would recompute the product, so: "no checker" family (one-shot, iterative, vote,
           self-repair) and "weak checker" family (remainder checks mod 9/11/7 that never reveal the answer).
           Note: for small products remainder checks are nearly exact; at 5 digits (products < 1e10) they are weak.
Testbed:   digits tried in order 5, 4, 3; the first where the large model's iterative attempt beats the small
           one's by >= 10 points (and the small one gets >= 5%) is the testbed. If none, arithmetic can't
           answer the size question either.
Metric:    C4-size PASS (per family) if at some equal-compute level the small model's best >= the large
           model's best; FAIL if the small model is below at every level. No-checker family is the headline.
Smoke:     tiny model, 2 digits: iterative 32%; vote16 32%; self-repair 32%; modcheck16 70%; rand-repair+mod 72%.
Result:    5 digits: train loss small ~0.92, large ~1.13. iterative small 0.0%, large 0.1%; best anything 0.7%.
           4 digits: train loss small ~0.32, large ~0.85 (still dropping). iterative small 8.6%, large 0.3%.
             small, no checker: vote64 8.9%, self-repair 9.6% (flat).
             small, weak checks: rand-repair+mod<=100 91.9% at 28 passes; sample+modcheck64 89.7% at 512.
Verdict:   testbed FAIL at 5 digits (small < 5%) and at 4 digits (large < small: recipe inversion; the large
           model is undertrained at lr 5e-4). Size comparison invalid -> tuned recipe is a new entry.
           Consistent with Sudoku: no checker, extra decisions buy nothing; with a cheap checker, ~10x accuracy,
           refinement the most efficient arm. Caveat: remainder checks catch near-miss errors almost always,
           so against this model they act nearly as an exact checker.

## (pre-registered)  02_search  arithmetic, 4 digits, recipe fixed for size
Change:    both models 40k steps (was 20k); small keeps lr 5e-4, large uses lr 2e-4 (standard lower rate for a
           larger transformer; chosen before any result, not tuned on test).
Config:    arith.py train --size small --digits 4 --steps 40000 --tag _40k
           arith.py train --size large --digits 4 --steps 40000 --lr 2e-4 --tag _lr2e4_40k
Testbed:   valid only if the large model's final training loss is below the small one's AND its iterative
           accuracy beats the small one's by >= 10 points. If not, arithmetic can't answer the size question
           under this budget, and C4's size half is reported as untested.
Metric:    if valid, the same C4-size lines as before (per family; no-checker is the headline).
Result:    final train loss small ~0.30, large ~0.17. iterative small 9.0%, large 40.6% (+31.6).
           no checker: small best 9.1% (one-shot) at any compute; large 39.4-40.6% (vote64 40.3%, self-repair 39.8%).
           weak checks: small rand-repair+mod<=100 97.7% at 21 passes, modcheck64 96.7% at 512;
                        large rand-repair+mod<=100 98.0% at 78, modcheck64 95.5% at 2721.
Verdict:   testbed VALID. C4-size, no checker: FAIL (small 9% at every level vs large 39-41%: extra decisions
           can't replace parameters without a checker). With remainder checks: PASS (small 97.7% at 21 passes vs
           large 39.4% at <= 21; large needs ~4x compute to match). Refinement again the efficient arm.
           Overall C4: decisions substitute for parameters when, and only when, a cheap checker exists.

## (pre-registered)  01_unified_menu  replication on a second repo
Question:  Does the code result (rule: fewer errors than the LM, >1 tok/step, gains tracking overlap) hold on
           a repo that isn't the author's own?
Config:    NAME=<repo> OWN=<path> bash run_cv.sh   (same shared LM runs/code_lm, same vocab; 5 folds)
           The repo must not be one of the libraries in CORE's venv (the LM trained on those).
Metric:    replicates if the rule (match >= 4, repo + same file) makes fewer errors than the LM in >= 4/5 folds
           AND its mean tok/step >= 1.25. Report the coverage correlation and the low-overlap third either way.
Prediction: smaller gains than CORE if the repo repeats itself less; coverage correlation strongly positive again.
Amendment (2026-11-18, written after fold 0 only, before folds 1-4 and before any strict number):
           fold 0 shows a val <unk> rate of 22.8% (CORE: ~4%; the vocab was built on CORE + its libraries, and
           lm-eval holds many non-English prompt strings). Scoring counts <unk> == <unk> as correct, so the LM
           and especially copying (long runs of <unk> match exactly) get free tokens. The original metric stands
           and is reported as written. Added: the same metric under strict scoring (emitting <unk> is always an
           error; run_cv_strict.sh, head2 --unk-is-error). Replication is claimed only if BOTH versions pass the
           line. If the original passes and strict fails, the verdict is "confounded by <unk>", not "replicates".
Result:    ORIGINAL scoring (lm-evaluation-harness, 811 held-out files over 5 folds; val <unk> 22.8/10.4/7.0/7.2/9.2%):
           fold   LM err | rule m4 own+self tok/step, err | head tok/step, err
             0     365   |  2.983  176                    |  2.412  168
             1     390   |  2.355  246                    |  1.995  236
             2     377   |  2.388  231                    |  2.104  218
             3     385   |  2.682  200                    |  2.317  193
             4     390   |  2.373  242                    |  2.040  229
           mean    382   |  2.556  219 (-42.6%)           |  2.174  209 (-45.3%)
           rule beats LM in 5/5 folds; mean 2.56 tok/step (line: 4/5 and >= 1.25). Coverage correlation +0.87.
           Most covered third: LM 355 err, rule 7.20 tok/step at 17 err. Least covered third: LM 417, rule 1.63 at 382.
           Descriptive (not pre-registered): ~46% of held-out files have coverage 1.00, i.e. the repo holds dozens
           of near-identical task files (one 186-token utils.py appears ~60 times). The fold with the highest <unk>
           rate (fold 0) has the highest tok/step. Some files with coverage < 0.15 get MORE errors with the rule.
           STRICT scoring (emitting <unk> is always an error; rule m4 own+self):
           fold   LM err | rule tok/step, err
             0     446   |  2.528  271
             1     463   |  2.116  327
             2     443   |  2.175  304
             3     441   |  2.442  267
             4     448   |  2.187  308
           mean    448   |  2.289  295 (-34.1%)
           rule beats LM in 5/5 folds; mean 2.29 tok/step. Coverage correlation +0.86.
           Most covered third: LM 437, rule 5.05 tok/step at 123 err (<unk> 10.7%).
           Least covered third: LM 459, rule 1.57 tok/step at 425 err (-7%; <unk> 7.1%).
Verdict:   REPLICATES under both scorings (5/5 folds, >= 1.25 tok/step). Strict scoring removed ~a quarter of the
           gain (-43% -> -34%; 2.56 -> 2.29 tok/step): <unk> inflated the original numbers but did not create the effect.
           Mechanism confirmed a second time: gains track overlap with the rest of the repo (+0.86, CORE +0.92).
           Caveats kept: about half the held-out files are near-copies (lm-eval duplicates task utils), so the mean
           is driven by boilerplate; on files with little overlap the gain is small (-7%) and on some files with
           coverage < 0.15 the rule is worse than the LM. Next real fix: byte-fallback vocab (no <unk>).

## Note  2026-11-18  async checkers (discussion with DeepSeek, not yet tested)
- Refinement only needs a cheap comparator in the loop; a slow certifier (type checker, tests, Lean) can run
  asynchronously off-chip while the FPGA works on other candidates or other problems (latency hiding).
- Caveat from our own results: in arithmetic the checker decided when to stop; refills were random. A slow
  checker on that path makes the sequential loop checker-bound, and hiding the latency with many parallel
  candidates moves refinement back toward parallel sampling. Measurable in simulation: add a verdict lag of
  L rounds and compare accuracy and wasted passes at fixed compute.
- For Lean-scale checkers the system is bounded by checker throughput, so a fast on-chip filter (proxy check)
  in front of the slow certifier is what makes the speed useful.

## Note  2026-11-18  checkers built "inside the box" (discussion, not yet tested)
- The FPGA has far more time than space, so small checkers can be programs on a tiny on-chip processor
  (soft RISC-V core) rather than wired logic. Worth it only for small checks where the trip to the host
  costs more than the check (parsing, bracket balance, rule checks, tiny unit tests); heavy checkers stay off-chip.
- On Zynq-type boards the ARM cores on the same die are the "room next door" for medium checkers.
- Learned checker: every slow verdict is a labelled example; train a small fast proxy that predicts it,
  so more candidates are filtered on-chip and fewer go out. Testable on code: predict "tests pass".
Plan when back: (1) second-repo replication (run_cv.sh), (2) join the halves on code: small code model +
repo store + refinement against cheap checks, with simulated verdict lag and a learned test-pass proxy.

## (pre-registered)  02_search  latency and branch diversity (plan item 4)
Question:  (a) How long does one sequential refinement round take on the GPU at batch 1, compared with an FPGA?
           (b) Do N randomized repairs from the same start explore different outcomes, or collapse?
Config:    python latency.py --run runs/sudoku_small   (30 clues; batches 1,8,32,128,1024; 200 failed puzzles,
           16 branches, <= 100 rounds each). Run alone on the GPU (nothing else running).
Metric:    (a) Pre-registered line (from DeepSeek): the FPGA is worth pursuing for sequential refinement if GPU
           batch-1 round latency >= 10x the FPGA per-pass time. The FPGA number here is an ANALYTIC PLACEHOLDER
           (2048 ternary MAC lanes @ 200 MHz, MACs counted from the model shape); the verdict is provisional
           until the Vivado estimate (plan item 7) replaces it, and the line itself does not move.
           Throughput (batched) and energy are reported separately, not folded into the verdict.
           (b) Parallel branches are worth keeping in the design if any-of-16 >= single-branch success + 10 points.
           Report distinct end grids and the share of puzzles where all branches agree.
Prediction: (a) the GPU is launch/overhead-bound at batch 1, so per-round time barely changes from batch 1 to 32.
           Analytic small model ~400M MACs/pass -> ~1 ms at the assumed lanes; the 10x line is NOT obviously met.
           (b) any-of-16 well above single (branches diverse), since randomized repair beat deterministic.
Result:    RTX 3080, small Sudoku model (4.75M):
           batch   pass ms   round ms   us per puzzle-round
              1     4.76      9.33        9329
              8     6.24      6.41         801
             32     7.48     11.78         368
            128     7.32     12.13          95
           1024    36.71     70.02          68
           Analytic FPGA placeholder: 403M MACs/pass, 2048 lanes @ 200 MHz -> 0.98 ms/pass.
           GPU batch-1 round / FPGA = 9.5x (pass only: 4.8x).
           Branches (200 puzzles greedy fails, 16 randomized repairs each, <= 100 rounds): 2.2 distinct end grids
           of 16 on average; single branch 79.2%, any of 2/4/8/16: 81.5/81.5/82.0/82.5%; branches agree on
           success/failure for 95% of puzzles (independent branches would give ~100%).
Verdict:   (a) provisional FAIL, just under the line (9.5x vs 10x), on an assumed FPGA figure; the Vivado estimate
           decides. Prediction confirmed: the GPU is overhead-bound, pass time is flat from batch 1 to 128, so
           128 parallel chains cost the GPU about the same as one. The FPGA's case cannot rest on parallel
           throughput; it rests on single-chain latency (and energy), where the margin is ~10x, not 100x.
           (b) FAIL (+3.3 points vs +10 line): randomized repairs from one start collapse to ~2 outcomes. The
           failures are attractors, not bad luck. Value is in sequential depth, not in parallel branches from the
           same start. Untested knobs that could change this: different starting solves, higher repair temperature.

## (pre-registered)  02_search  amendment: fair GPU baseline for the FPGA comparison
Written before any tuned number exists. The 9.5x above compares an untuned PyTorch GPU round (Python and
launch overhead included) with an analytic FPGA pass. For the deciding comparison (plan item 7):
           GPU side: batch-1 pass replayed as a CUDA graph (latency.py "graphed ms"), i.e. overhead removed.
           FPGA side: Vivado clock/resources + Verilator cycles per pass for the same model shape (ternary).
           Pass vs pass on both sides; the checker/bookkeeping is costed separately on each.
           Same line: FPGA worth pursuing for sequential refinement if tuned GPU batch-1 pass >= 10x the
           FPGA pass. The earlier 9.5x stays recorded as the untuned, provisional number.
Config:    python latency.py --run runs/sudoku_small --latency-only
Result:    batch   pass ms   graphed ms   round ms
              1     5.61       0.491      11.45
              8     5.88       0.624       9.66
             32     4.80       1.570       7.78
            128     6.19       5.422      14.24
           1024    36.81      36.420      80.83
           ~90% of the untuned batch-1 pass was Python/launch overhead. Tuned GPU batch-1 pass 0.49 ms vs the
           analytic FPGA placeholder 0.98 ms: 0.5x (the GPU is FASTER than the assumed FPGA). Untuned round/FPGA
           this run: 11.7x (was 9.5x; the untuned number is noisy, which is another reason not to use it).
           Graphed batch 128: 51.6 GMAC in 5.4 ms, ~9.5 TMAC/s effective.
           To clear 10x the FPGA would need <= 49 us per pass = ~8 TMAC/s ternary, i.e. ~40k add/sub lanes at
           200 MHz. Rough fit (not Vivado): a KV260 (~117k LUTs) holds well under that with accumulators and
           adder trees; a large datacenter FPGA might.
Verdict:   provisional FAIL by a wide margin for THIS model size (4.75M params, 403M MACs/pass): with overhead
           removed, the GPU is already sub-millisecond at batch 1. Vivado can't rescue a 20x gap on a hobby board.
           What's left for the hardware half, all testable:
           (1) smaller models: the GPU has a latency floor (~0.4-0.5 ms graphed, mostly fixed cost), while FPGA
               time scales with MACs, so below some model size the FPGA wins latency; measure the GPU floor vs size.
           (2) energy per solved puzzle (a KV260 draws ~10 W; a 3080 far more), needs a power meter or board.
           (3) the per-round bookkeeping (CPU, ~6-11 ms here) is now the real bottleneck on the GPU path; it must
               move onto the GPU before any comparison of whole rounds is fair.


## (pre-registered)  02_search  GPU latency floor vs model size (where could an FPGA win?)
Config:    python size_sweep.py   (untrained Sudoku-shaped models, d 32-384, layers 1-6; CUDA-graph batch-1 pass;
           GPU otherwise idle). FPGA side: analytic, 2048 and 8192 add/sub lanes @ 200 MHz (assumptions).
Metric:    descriptive: GPU floor, and the largest model with GPU/FPGA >= 10x per lane assumption.
           Follow-up line (fixed now): the FPGA niche "exists" only if a model at or below that size, trained the
           same way, reaches >= 90% on 30-clue Sudoku with randomized repair <= 100 rounds (C4: decisions replacing
           parameters). If the crossover model can't do the task, the niche is empty for this task.
Prediction: GPU floor ~0.3-0.5 ms nearly flat below ~1M params; crossover around 0.1-0.5M params at 2048 lanes.
Result:    RTX 3080, CUDA-graph batch-1 pass. GPU floor 76 us (d128 L1 ~79 us, d32 L1 98 us); time grows mostly
           with LAYERS (~40-60 us per layer), little with width: d32 L2 105 us, d64 L2 110, d128 L2 123, d256 L6 443.
           Analytic FPGA (shared adders, MACs / lanes): >= 10x holds up to d32 L6 (0.08M params) at 2048 lanes and up
           to d64 L6 (0.30M) at 8192 lanes. Examples: t32x2 shape 15x / 60x; t128x2 shape 1.4x / 5.7x.
           (A fully wired model would be faster than the shared-adder estimate: ~1-2 us for a 2-layer tiny model.)
Verdict:   prediction partly wrong: the GPU floor is ~80-110 us, not 300-500 us. Crossover close to the low end of
           the predicted range. Follow-up line (fixed earlier): the niche exists only if a model at or below the
           crossover size reaches >= 90% on 30-clue Sudoku with repair <= 100. Tiny sweep: t64x2 (0.1M) 33.6%,
           t128x2 (0.4M) 50.2%. EMPTY for this task: nothing small enough to win 10x is good enough on Sudoku.
           The niche question moves to easier jobs (menu ranking, checks) and to experiment 04.

## (pre-registered)  02_search  incremental evaluation during repair
Config:    python incremental.py --run runs/sudoku_small   (200 puzzles greedy fails, randomized repair <= 100)
Metric:    (a) exact change between rounds: per layer, share of positions whose input moved by > 0.01/0.03/0.1/0.3
           (relative L2). Descriptive: tells whether exact incremental updates could save compute.
           (b) stale policy (recompute changed cells only, reuse every other cached output): worth pursuing if
           solved is within 2 points of full recompute while compute share <= 0.5.
Prediction: (a) layer 0 moves ~10-15% of positions; by the last layers most positions move > 0.03 (attention spreads
           the change), so exact incremental saves little. (b) the stale policy loses well over 2 points.
Result:    200 puzzles greedy fails, repair <= 100. full recompute: 79.0% solved.
           exact change between consecutive rounds (share of positions whose layer input moved by > tau):
           layer   >0.01  >0.03  >0.1  >0.3
             0     0.01   0.01   0.01  0.01
             1     0.09   0.05   0.01  0.01
             3     0.15   0.09   0.02  0.01
             5     0.17   0.11   0.03  0.01
           stale policy (recompute changed cells only): 71.0% solved at 0.8% compute.
Verdict:   (a) prediction WRONG: change between rounds is sparse at every layer, not spread by attention: even in
           the last layer only 11% of positions move by > 0.03 and 3% by > 0.1. An exact-ish incremental policy that
           recomputed only the positions that really move would need ~10-17% of the compute (a CEILING: it assumes
           we know which positions move without computing them).
           (b) the stale policy FAILS its line: -8 points (79.0 -> 71.0%), though at under 1% of the compute.
           The useful policy is in between: recompute the changed cells plus the ~10% that move most; needs a cheap
           predictor of which ones (e.g. Sudoku peers of changed cells, or attention to them). Worth a test.
           Side finding (interpretation): only ~1% of cell INPUTS change between consecutive rounds on failed
           puzzles, i.e. repair keeps blanking and refilling almost the same cells. That is the attractor seen in
           branch diversity (16 branches -> ~2 outcomes), now visible from inside the loop.

## (pre-registered)  02_search  tiny ternary models: can a wireable model do the task with refinement?
Why:       the FPGA's unique trick is weights as wiring (ternary: +1 = add, -1 = subtract, 0 = nothing), giving
           ~microsecond passes, but only tiny models fit. TerEffic-style on-chip RAM fits our 4.75M model on a KV260
           but is ~GPU-par on speed there. So everything hinges on how small a useful model can be.
Config:    run_tiny.sh: sizes t32x1, t32x2, t64x1, t64x2, t128x2 (d 32-128, 1-2 layers), trained with ternary
           encoder weights (absmean, straight-through), 20k steps, lr 1e-3; plus a full-precision t64x2 twin.
           Eval: sudoku.py eval, 1000 puzzles, 30 clues, randomized repair <= 100 rounds, sample+check up to 8.
Metric:    smallest ternary model with rand-repair<=100 >= 90%. Report nonzero ternary weights and a wired-logic
           estimate at ~5 LUTs per nonzero weight (ASSUMPTION until Vivado; KV260 ~117k LUTs -> ~23k nonzero).
           Niche on a KV260-class board exists only if that model is within the wired budget.
           Ternary cost: t64x2 ternary vs full precision, same eval.
Prediction: d32 models far below 90%; t64x2 somewhere 30-80%; t128x2 maybe >= 90%. Most likely nothing useful fits
           a KV260 fully wired (only the d32 models do), which pushes toward the cascade.
Addition (same day, before any run): Mamba-style twins m32x1 ... m128x2 (bidirectional selective scan over the
           81 cells in raster order, no attention; ternary projections; ~15% more params than the attention twin).
           Why: attention multiplies activations by activations across all cells, the costly part to wire; the scan
           is elementwise with a tiny state that fits in registers. Line: a Mamba model "holds" if its
           rand-repair<=100 accuracy is within 5 points of the same-width ternary attention model. Prediction:
           worse than attention on Sudoku (a raster scan sees rows well, columns and boxes poorly).
Result:    1000 puzzles, 30 clues. iterative / rand-repair<=100 (passes used, in t32x1 units):
           attention, ternary:  t32x1 0.0 / 0.0     t32x2 2.6 / 21.4 (172)   t64x1 0.0 / 3.9
                                t64x2 7.1 / 33.6 (559)   t128x2 16.0 / 50.2 (1715)
           attention, full precision: t64x2 11.9 / 48.1 (459)
           Mamba-style, ternary: m32x1 0 / 1.6, m32x2 0 / 1.3, m64x1 0 / 1.1, m64x2 0 / 1.0, m128x2 0 / 0.8
           sample+check N=8: t32x2 4.5, t64x2 14.8, t128x2 41.5, t64x2 fp 34.3.
Verdict:   FAIL: no ternary model up to 0.4M params reaches 90% (best t128x2, 50.2%). Repair multiplies what the
           tiny models can do (t32x2: 2.6 -> 21.4%, t64x2: 7.1 -> 33.6%), but each 4x in size adds only ~13-16
           points; extrapolating, 90% on 30-clue Sudoku needs ~1M+ params, far beyond wiring on a KV260.
           One-layer models are useless (~0%): two layers are the minimum here.
           Ternary cost at t64x2: -14.5 points (48.1 -> 33.6%). Not small at this size.
           Mamba FAILS its line by a wide margin (e.g. m64x2 1.0% vs t64x2 33.6%), and gets WORSE with size, which
           points at our implementation, not at Mamba as such. Likely cause (diagnosis, not tested): dt is not
           initialised the Mamba way, so softplus(dt) ~ 0.7 and the state decays by exp(-0.7 n) per cell: memory of
           ~1-2 cells, i.e. an almost local model that cannot see columns or boxes. A fixed init is a new run with
           its own line, not a rescue of this one.
           Cascade pick by the pre-set rule: the ternary model within the wired budget (<= 23k nonzero) with the
           best rand-repair accuracy: t32x2-tern (21.4%; 24,576 ternary weights, 15,472 nonzero = 63%, within budget).

## (pre-registered)  02_search  cascade: wired tiny model first, RAM model only when unsure
Config:    cascade.py --tiny <T> --big runs/sudoku_small. T chosen now, before results: the ternary model (attention
           or Mamba) within the KV260 wired budget (<= 23k nonzero) with the highest rand-repair<=100 accuracy; if none is above 5%, the
           smallest ternary model that is. Thresholds c = 0.5-0.99; same solve + repair loop as sudoku.py.
Metric:    worth pursuing if some c keeps solved within 2 points of big-only with escalation rate <= 0.2.
           Estimated time per puzzle from ASSUMED pass times (1 us wired, 600 us RAM) reported, not judged.
Result:    tiny t32x2-tern (15,472 nonzero), big small (4.75M). 1000 puzzles, 30 clues.
           policy      solved  passes  escalated
           tiny only   20.8%   91.0    0.000
           c=0.5       23.2%   88.7    0.026
           c=0.7       30.0%   81.5    0.349
           c=0.8       55.8%   55.6    0.486
           c=0.9       73.1%   37.9    0.711
           c=0.95      76.6%   33.8    0.827
           c=0.99      77.0%   33.3    0.957
           big only    93.1%   17.2    1.000
Verdict:   FAIL, clearly: no threshold gets within 2 points of big-only, at any escalation rate. Even escalating 96%
           of passes leaves the cascade 16 points below big-only, so the cascade loses accuracy beyond what
           escalation explains. Two causes, not separated by this run: (1) the tiny model is confidently wrong: the
           few passes it keeps place wrong digits that repair can't undo (attractors again); (2) a design confound in
           cascade.py: the tiny model picks WHICH cells to fill even when the big model fills them.
           Lesson: the tiny model's own confidence is not a usable gate. A gate should come from the checker
           (escalate on a rule conflict) or a calibrated signal, and the cell choice should follow the escalation.
           That is a new design with its own line, not a rescue. The estimated time column is not judged (assumed
           pass times), but note the cascade also used MORE passes than big-only at every threshold.

## (pre-registered)  03_pbe  stage A: programming by example, size vs decisions with test tiers
Task:      typed list DSL (16 list->list ops, 7 reducers, values saturate to [-64, 64]). Hidden program of 1-5 ops
           (+ optional reducer); 5 visible input/output examples shown, 10 hidden tests. Eval: 1000 tasks of
           3-5 ops (seed 2); their program texts are banned from training. Exact type mask at decode time.
           Solved = passes all 5 visible AND all 10 hidden. Hidden tests are never used for selection.
Config:    pbe.py train --size small --steps 30000            (lr 5e-4)
           pbe.py train --size large --steps 30000 --lr 2e-4  (lr fixed in advance, lesson from arithmetic)
           pbe.py eval --runs runs/pbe_small runs/pbe_large   (temp 1.0; N up to 64; repair depths up to 100)
Testbed:   valid only if small greedy is between 5% and 60%, large final loss < small, and large greedy >= small
           greedy + 10 points. Otherwise the size question is untested here (report the rest as descriptive).
Metric:    C4-size, per family, compute in small-model decodes (large costs its param ratio):
           no checker (greedy, vote) is the headline: PASS if small's best at some compute <= 100 >= large's best
           at the same compute AND above large greedy. Same line for + visible refinement and + visible selection.
           Tiers: report the visible tier's false-accept rate (passes 5 visible, fails hidden). If false accepts
           exceed 20% of accepted programs at N=64, the visible tier is "weak" and stage B treats hidden as the
           slow certifier behind a weak fast filter.
           Ceiling (sample + hidden check) reported as a ceiling only.
Prediction: same shape as Sudoku and multiplication: no checker FAIL, visible checks PASS, refinement the cheapest
           arm. New: visible checks are incomplete here, so false accepts are non-zero and grow with N (selection
           overfits the visible tests); refinement should overfit less than wide sampling.
Pilot:     (bug/difficulty check, not counted) small, 3000 steps: loss 5.18 -> 1.40. greedy 20.6%, repair<=5 28.2%
           at 4.6 decodes, sample1 12.0%, vote8 15.5%, visible-check8 32.6% (hidden ceiling8 33.6%); false accepts
           1.1% (N=1), 6.6% (N=8) of tasks. Machinery sane; difficulty in range. Proceed to the full run.
Result:    final train loss small 0.893, large 0.857. greedy small 54.3%, large 55.6% (+1.3).
           small: repair<=5/10/20/50/100: 59.5/63.7/66.3/71.6/74.2% at 2.6/3.9/6.0/10.5/16.2 decodes;
                  visible-check N=1..64: 43.9/53.5/59.5/64.7/68.6/71.3/73.5%; vote64 53.4%; hidden ceiling64 85.2%.
           large: repair<=100 75.6% at 78.5 (small-model) decodes; visible-check64 72.9%; vote64 55.1%; ceiling64 87.0%.
           visible-tier false accepts (share of tasks) small N=1..64: 7.0/9.2/12.2/14.2/15.6/16.7/18.1%;
                  large: 9.5/11.8/14.4/16.2/17.7/18.8/19.7%. As a share of accepted programs at N=64:
                  small 18.1/91.6 = 19.8%, large 19.7/92.6 = 21.3%.
Verdict:   testbed INVALID for the size question: large greedy beats small by 1.3 points, not >= 10 (both other
           conditions hold). C4-size is untested on PBE, as pre-registered; the rest is descriptive.
           Descriptive: same shape as Sudoku and multiplication. No checker: sampling/voting never beats greedy.
           Refinement on visible tests is the cheapest arm: small +20 points (54 -> 74%) at 16 decodes, the large
           model gets the same +20 at ~5x the compute. Selection reaches 73.5% at 64 decodes.
           Tiers: the visible checker is borderline weak (false accepts ~20% of accepted at N=64: small 19.8%, just
           under the line; large 21.3%, over it) and false accepts grow with N, as predicted. The incomplete checker
           costs ~12 points at N=64 (73.5% picked vs 85.2% present among the samples).
           Interpretation (not tested): 5x parameters buy ~1 point, while the right program is among 64 samples 85%
           of the time. The bottleneck on this task is choosing, i.e. the checker, not model size.
           Gap: repair's own false-accept rate was not measured, so "refinement overfits the visible tests less than
           wide sampling" is untested. Instrument it before stage B.

## Note  2026-11-19  hardware-half frontiers queued behind the tiny sweep (each gets its own pre-registration before it runs)
Framing settled today (discussion with ChatGPT, Gemini, DeepSeek; numbers below are their estimates or mine, NOT measured):
- Speed on an FPGA ~ multiply-adds per pass / (adders on chip x clock), whether weights are wired or in on-chip RAM.
  Storage decides what fits (RAM: millions of ternary weights; wiring: tens of thousands); model SIZE decides us vs ms.
- Prior art to cite: TerEffic (ternary LLM fully on-chip, 1.6-bit packing), hls4ml transformers (~1-2 us latency),
  LogicNets / PolyLUT / NeuraLUT (neurons as LUT truth tables), LightMamba (FPGA Mamba), FINN (binary/bit-serial).
Queued, in order, after run_tiny.sh picks a size:
  1. Measured logic cost: Yosys synth_xilinx (here) and later Vivado 2025.2 (downloading) of one trained ternary layer:
     wired adder tree vs bit-serial vs RAM + shared adders, at activation widths 1/2/4/8 bits. Replaces "~5 LUTs/weight".
  2. Knobs on the chosen size: activation bits (8/4/2) and sparsity: (A) higher zero threshold in training,
     (B) post-hoc magnitude zeroing, (C) zeroing + layer least-squares repair + re-rounding to {-1,0,+1}
     (weightlab's mechanism, SparseGPT-like); (D) agent-driven (weightlab) only if C beats A. Plot nonzeros vs accuracy.
  3. Third architecture: fixed-decay (non-selective) scan, fully static weights (no activation x activation products).
  4. Fourth: binary fan-in-limited LUT network on the 729-bit Sudoku encoding (cell x digit), with the repair loop.
     Trap: a hand-built constraint-propagation circuit solves Sudoku outright; only LEARNED rules count, so the real
     test of this frontier is PBE, where no circuit can be hand-written.
  5. Tiny ranker on code menus (DeepSeek's point: the deployed job is ranking menus, not solving from scratch):
     a ternary ranker of ~25-100k weights seeing only menu candidates + provenance signals (match length, source,
     share, count), no 5M LM underneath. Line: fewer errors than the zero-parameter rule (m4 own+self) at equal or
     higher tok/step on the lm-eval folds. Also report the menu's recall@k (the ceiling any ranker works under).

## (pre-registered)  03_pbe  candidates checking each other (behavioural agreement)
Config:    agree.py --run runs/pbe_small (and runs/pbe_large); N = 8/16/32/64 samples at temp 1.0; 20 fresh unlabeled
           inputs per task from the task input distribution (never the hidden tests; no outputs known).
Metric:    (a) visible+behaviour (largest behaviour cluster among visible-passing samples) vs visible-first: worth
           keeping if +3 points or more at N=64, with fewer false accepts. (b) behaviour only (no checker) vs text
           vote: does behaviour-agreement work as a checker substitute? Descriptive, but line: beats greedy (54.3%).
Prediction: (a) +3 to +6 points, closing part of the 73.5 -> 85.2 gap; (b) behaviour-only above text vote, maybe
           still below greedy at temp 1.0.
Result:    N     visible-first  vis+behaviour  behaviour only  text vote  ceiling  false accepts vf / vb
           small 8     63.4           64.1           52.4            48.5       69.6     14.8 / 14.1
                 16    67.1           68.7           53.6            51.8       75.4     16.0 / 14.4
                 32    70.3           72.1           54.9            53.9       80.6     17.2 / 15.4
                 64    73.3           74.8           54.3            53.5       85.4     18.0 / 16.5
           large 64    74.3           76.5           56.9            55.8       86.6     18.4 / 16.2
           (greedy: small 54.3, large 55.6)
Verdict:   (a) FAIL, narrowly: visible+behaviour beats visible-first at every N and size, but by +1.5 (small) and
           +2.2 (large) points at N = 64, under the +3 line; false accepts drop by ~1.5-2 points.
           (b) behaviour-only = small greedy (54.3 vs 54.3, line was "beats") -> FAIL for small; large 56.9 vs its
           greedy 55.6 -> passes for large. Behaviour beats text voting by ~1 point at both sizes.
           Interpretation (not tested): agreement helps less than hoped because wrong programs agree with each
           other too: the model has favourite wrong programs and samples them repeatedly, so the biggest behaviour
           cluster is often a shared mistake. The 11-point gap to the ceiling (74.8 vs 85.4) stays mostly open.
  6. Menu + repair on code (never tried together: menus so far had no repair, repair so far had no menus):
     the tiny ranker writes held-out code from menus; checker = parses (Python ast) + no undefined names
     (pyflakes-style), never the true code; on failure, randomized repair re-chooses a few recent decisions from
     the menu. Compared at equal decisions: ranker, ranker + repair, zero-param rule, rule + repair (falls back to
     lower-ranked candidates). Scored on errors vs truth. Warning for the line: "parses + names defined" is a very
     weak checker; if parse rate rises but errors don't fall, the checker is too weak for code (-> tests next).
     Plus a dump mode: per decision, chosen candidate, runners-up, source, and what repair changed.

## (pre-registered)  02_search  cascade, take 2: confound check + checker-gated cascade
Why:       take 1 failed and had a confound (the tiny model chose the cells even on escalated passes; verified in
           cascade.py's solve phase: cells came from the tiny model's probabilities, digits from the big model's).
Config:    (a) cascade.py --tiny runs/sudoku_t32x2_tern --big runs/sudoku_small --big-picks  (same confidence gate,
           escalated passes let the big model choose its cells). Diagnostic: how much of take 1's loss was the
           confound. (b) cascade.py ... --gate checker: no confidence at all; the tiny model proposes each pass, the
           rule checker looks at the cells it just filled, and any rule conflict among them sends that puzzle's pass
           to the big model, which chooses its own cells. Same solve + repair loop, 1000 puzzles, 30 clues.
Metric:    same line as take 1, unmoved: within 2 points of big-only with escalation rate <= 0.2.
Prediction: (a) closes part of the gap at high c, still fails. (b) accuracy much closer to big-only than any
           confidence threshold, but escalation well above 0.2 (a 21% model's proposals often conflict), so FAIL on
           the line; the number to watch is accuracy vs escalation compared with take 1's curve. Known blind spot:
           a wrong digit that breaks no rule yet passes the gate.
Result:    (a) confidence gate + big picks its cells:
           c       solved  passes  escalated      c       solved  passes  escalated
           0.5     23.2%   88.7    0.026          0.9     88.7%   22.1    0.741
           0.7     30.5%   80.6    0.354          0.95    92.6%   17.8    0.864
           0.8     60.3%   51.0    0.486          0.99    93.4%   17.1    0.970
           big only 93.1% at 17.2 passes; tiny only 20.8%.
           (b) checker gate: 50.3% solved, 59.9 passes, escalation 0.926.
Verdict:   both FAIL the line (within 2 points of big-only at escalation <= 0.2).
           (a) The confound explained nearly all of take 1's loss: at c = 0.99 the gap went from -16 to +0.3 points.
           But matching big-only needs ~86% of passes escalated (c = 0.95: 92.6%); at <= 20% escalation the cascade
           solves ~25%. The tiny model can safely take only ~14% of the passes on 30-clue Sudoku.
           (b) Prediction wrong: the checker gate is much WORSE than the confidence gate (50% at 93% escalation).
           Its blind spot dominates: early on, with many cells blank, a wrong digit rarely breaks a rule, so the
           tiny model's wrong digits pass the gate and lock in. A rule checker alone is a poor gate early in a solve.
           Untested next step: gate on confidence AND conflicts; neither alone works.

## (pre-registered)  04_granular  can one model make both fine and coarse decisions? (Wick's idea, 2026-11-19)
Why:       never tested: every model so far was either an LM (01, with spans of the same kind) or a single-task
           solver (02, 03). The thesis says next-token prediction is a subset of decisions; whether ONE set of weights
           learns both, at what size, and at what cost, is unknown. Only hint: 01 run 1 (joint LM + menu objective,
           5M) made the LM 31% worse before we isolated the head, i.e. interference, sidestepped, never measured.
Task:      TinyStories (01's tokenizer and data). Training example: a window of exactly N = 64 tokens from anywhere
           in the text (not natural paragraphs, so short chunks occur at every kind of position); prefix length
           i ~ U[1, 63]; chunk length L sampled separately (L = 1 with p = 0.3, else log-uniform in [2, 64 - i]).
           Question: given the first i tokens, pick the correct next L tokens.
Menus:     decoy menu (K = 32, all of length L): the true chunk plus hard decoys: chunks starting with the SAME first
           token taken elsewhere (kills the seam shortcut), the true chunk perturbed (two tokens swapped, one token
           replaced, sentence order swapped), and random chunks. Vocabulary menu (L = 1): all 8192 tokens.
           Realistic menu: 01's store candidates + vocabulary, labelled by prefix credit (the candidate matching the
           truth for the longest stretch), as in 01's unified loss.
Model:     one transformer reads prefix + candidate chunk and scores it (cross-encoder); 1-token options scored by
           its LM head; all options of a menu in one softmax (01's unified menu, generalised).
Arms:      A: LM only (next-token over vocabulary).
           B: granular decoy menus only (L = 1 cases use 32-token decoy menus, never the full vocabulary).
           C: B's menus mixed with vocabulary menus (30%) and realistic menus (30%).
           Sizes 1M / 5M / 20M for every arm. Equal TRAINING COMPUTE per size (FLOPs; A gets more steps since its
           examples are cheaper); FLOPs reported.
Evals:     held-out TinyStories val windows, never seen in training or the store.
           E1 fine: next-token accuracy and perplexity over the full vocabulary (B scored by ranking all 8192 tokens
              as 1-token chunks, on 300 positions).
           E2 coarse: accuracy picking the true chunk among 32 hard decoys at L = 4, 16, 40.
           E3 writing: menu walk (choose, append, repeat) with store menus + vocabulary: tok/step and err/1k, as in 01.
Lines:     transfer: B's E1 next-token accuracy >= 90% of A's (relative), having never seen a full-vocabulary menu.
           both-in-one (5M): C within 5% of A's perplexity (relative) AND within 3 points of B's E2 at every L.
           writing: C's E3 err/1k <= A + match-length rule (01's m4) at >= equal tok/step.
           floor: descriptive: the C-vs-specialist gaps at 1M / 5M / 20M; "a floor exists" if both-in-one fails at
           1M and passes at 20M.
Prediction: transfer FAILS (B learns chunk discrimination, weak at full-vocabulary token choice); both-in-one fails
           at 1M and 5M with a small tax, maybe passes at 20M; writing passes (C can use spans like 01's models).
Prior art: contrastive predictive coding (pick the true future among decoys), story cloze (pick the ending), BERT's
           next-sentence prediction (too easy with random decoys: the reason for hard decoys here), 01's unified menu.
Result:
Verdict:

## (pre-registered)  02_search  cascade, take 3: puzzle-level (Wick: "repair before handing it to the big guy?")
Why:       takes 1-2 gated every PASS, mid-solve, where neither confidence nor rule conflicts are reliable. But
           Sudoku's checker is COMPLETE at the puzzle level (a valid grid is solved), so gate whole puzzles instead.
Config:    cascade.py --tiny runs/sudoku_t32x2_tern --big runs/sudoku_small --gate puzzle: the tiny model solves and
           repairs alone for D = 10/25/50/100 rounds; solved puzzles are final; the rest go to the big model from the
           ORIGINAL puzzle (the tiny model's grid is discarded, so its locked-in mistakes can't carry over).
Metric:    the line of takes 1-2 counts escalated passes, which this design would game (padding with cheap tiny
           passes lowers the share). So the line for take 3, fixed now: accuracy within 2 points of big-only AND
           big-model passes per puzzle at least 20% below big-only (17.2). Tiny passes reported, not judged.
Prediction: accuracy ~ big-only (no false accepts possible), big passes saved ~ tiny's solo rate (~20% at D = 100),
           right at the line; less at small D.
Result:    tiny repair depth D   solved   tiny solved   tiny passes   big passes/puzzle   big passes saved
           big only                93.1%        -             0             17.2               -
           10                      94.3%     12.9%          18.2             14.8             13.9%
           25                      94.6%     17.2%          30.8             14.0             18.7%
           50                      94.3%     19.7%          51.2             14.2             17.6%
           100                     94.4%     20.8%          91.0             13.9             19.1%
Verdict:   FAIL, narrowly: accuracy holds (and rises by 1.2-1.5 points: the tiny model solves some puzzles the big
           one misses) but big passes saved peak at 19.1%, just under the 20% line, as predicted. First cascade that
           works as designed: no accuracy cost, a real ~19% cut in big-model work, the tiny model's ~91 extra passes
           being cheap (wired). Why it works where takes 1-2 didn't: the gate is the COMPLETE checker at the puzzle
           level, so a tiny-model mistake can never be accepted, and escalation restarts from the clean puzzle.
           General lesson: escalate whole jobs on a complete check, not individual steps on confidence.

## (pre-registered)  01_unified_menu  tiny ternary ranker vs the zero-parameter rule (queue item 5)
Config:    ranker.py: a ternary transformer (r32: d32 x 2 layers, 24,576 ternary weights; r64: d64 x 2) that sees
           only the last 16 context tokens, each candidate's tokens and its 4 provenance signals (match length,
           source, share, count). No LM hidden state. Per candidate it scores every prefix length; decision as
           head2 (longest trusted prefix at tau 0.5/0.7/0.9, else the 5M LM's own token, same fallback as the
           rule). Trained per fold on the same positions as head2 (own repo stride 2 + 5000 library chunks), 8000
           steps. Walk: the 5 lm-eval CV folds, file cap 1500, STRICT scoring (<unk> is always an error).
           Embedding table (8192 x d) reported separately: it would be a RAM lookup, not wiring.
Metric:    PASS if at some tau the fold-mean errors are below the rule's (m4 own+self, strict: 295 err/1k) at
           fold-mean tok/step >= the rule's (2.289). Also report menu recall (a candidate matches >= 2 tokens),
           the ceiling any ranker works under. r32 first; r64 only if r32 fails by a little (within 5%).
Addition (2026-11-19, while r32 runs, before any result; Gemini's ablation): two provenance-only controls on the same
           folds and cached menus: prov_lin (logistic regression on the one-hot signals + length, 48 params) and
           prov_mlp (tiny MLP, ~3.7k params), no context and no candidate tokens. The tiny transformer counts as
           extracting signal from the text only if it beats the rule AND both controls (fold-mean err/1k at >= tok/step).
           If prov_* beats the rule but r32 doesn't beat prov_*, learning helps but reading the text doesn't.
Prediction: FAIL or a narrow pass: the rule already uses the strongest signal (match length); the learned 5M-LM
           head only beat it by ~4% on CORE. A 25k ranker without the LM's view of the code should find it hard.
Result:    r32 (24,576 ternary weights, ~16.8k nonzero after training; plus a 262k-entry embedding table), 5 lm-eval
           folds, strict scoring. Fold means:  rule m4 own+self 2.289 tok/step, 295 err/1k;  LM alone 448 err/1k.
           tau 0.5: 2.035 tok/step, 287 err/1k;  tau 0.7: 1.850, 292;  tau 0.9: 1.612, 308.  Menu recall at visited
           positions 0.48-0.58 (mean 0.520). Per fold the ranker at tau 0.5 has fewer errors than the rule in 5/5 folds
           (by 6-9 err/1k) and fewer tok/step in 5/5.
Verdict:   FAIL: at no tau does the ranker have fewer errors at >= the rule's tok/step. It trades: ~3% fewer errors for
           ~11% fewer tokens per decision, the same pattern as the 5M head on CORE. Whether that trade beats the
           rule's own curve (raising its match threshold also trades tokens for errors) is checked descriptively by
           ranker_summary.py against the m8 point. Learned choice has now failed to beat the free rule at 5M (with the
           LM's state) and at 25k (with 16 tokens of context).

## Note  2026-11-19  external review (Gemini, of the research brief): what we accept, what we reject, what changes
Accepted (they are right):
- C2 is overstated. The menu gains on code come from the ZERO-parameter rule; the learned 5M head matched its errors
  at fewer tok/step (CORE). Rewording: "menus help code; learning has not yet beaten the free rule". The running
  tiny-ranker test is exactly this question.
- Near-copy leakage: file-level CV lets copy-pasted files land on both sides. Needed: a split by near-duplicate
  cluster (MinHash or directory) before claiming generality. The least-covered third (-7%) is the honest floor so far.
- Teacher forcing: walks reset to the true text after each error, so "errors per 1k tokens" is not functional
  correctness. Needed: free rollout scored by execution (tests), not token match.
- Exp 04 has real design bugs, fixed BEFORE building (it has not run, so this is design, not a moved line):
  (a) one flat softmax over a token and a chunk that starts with it, with the chunk as target, pushes the true next
      token DOWN: the "tax" would be manufactured by the labels. Also a likely explanation of 01 run 1's -31% LM.
      Fix: dense next-token loss at every position always on, chunk acceptance as a separate objective (or a
      copy-vs-generate mixture gate, as in pointer-generator networks).
  (b) cross-encoding 32 candidates is ~30x the compute per emitted token: score chunks with a bi-encoder (prefix
      vector . chunk vector), as in CoG ("Copy Is All You Need", ICLR 2023, the direct precedent for C5).
  (c) equal FLOPs gave arm A ~63 labels per window vs ~1 for B/C: label every cut point of a window in one pass.
  (d) add a PREFIX-BLIND control (candidates scored with the prefix masked), so B can't pass as a fluency filter.
- The architecture board marked unbuilt on-chip parts green ("measured"): fixed (they work in software only).
- Grammar/scope masking BEFORE scoring beats post-hoc repair of syntax: queue item 6 changes to "mask invalid menu
  options, repair against tests".
- Missing control: a bigger model given the SAME checker at equal compute. Multiplication had it (25M with the
  remainder checks at <= 21 small-model passes: 39.4%); PBE and code did not.
- Sudoku at 30 clues is mostly local propagation; a classical propagation unit would beat the cascade's tiny model.
Rejected or corrected:
- "25M needed 67 passes vs 17": 67 is in SMALL-model units (25M passes cost 5.3x), i.e. ~13 real passes.
- "multiplication's 25M lacked the checker": it had the same checker at equal compute; their real point stands: the
  remainder checks inject exact arithmetic (mod 693), so the claim is "cheap symbolic checks fix neural slips", not
  "decisions replace parameters in general".
Their proposed next experiment (4 arms on deduplicated executable tasks, free rollout, equal compute including the
checker, vs zero-param rule, vs bigger model + same checker, vs REST-style training-free drafting) is adopted in
spirit. Caveat: from-scratch 5M/25M models cannot write Python (MBPP-style pass@1 ~ 0), so the task must be an
expanded DSL with a real >= 10-point size gap. To be designed and pre-registered after the ranker result.

## (pre-registered)  02_search  how low-rank are our trained models? (prior check for LittleBit-style layers)
Why:       LittleBit / LittleBit-2 (Samsung; NeurIPS 2025 and arXiv 2603.00042) store W ~ U V^T with BINARY factors plus
           row/column/latent scales, down to 0.1 bits per weight. In wires: 2 d r +/-1 wires instead of ~2/3 d^2
           ternary ones, so at r ~ d/16 a layer ~3-4x wider fits the same wiring budget (estimate). It works on big
           LLMs because their matrices are low-rank; tiny models may not be.
Config:    rank_energy.py on runs/sudoku_small, sudoku_t128x2_tern, sudoku_t64x2_tern, sudoku_t64x2 (fp),
           sudoku_t32x2_tern: per matrix (q, k, v, attn out, MLP up, MLP down), share of squared singular-value energy
           in the top min_dim/16, /8, /4 directions; same-shape Gaussian matrices as reference.
Metric:    descriptive, with a line for whether the factorized-binary training test is worth a GPU evening: trained
           latent matrices hold >= 1.5x the random reference's energy in the top 1/8 (random ~0.33 -> >= 0.50).
           Below that, factorization at low rank would throw away most of what these models learned.
Prediction: the 4.75M model clears it (some low-rank structure); the tiny models barely beat random (no redundancy).
Result:    share of energy in the top 1/16 / 1/8 / 1/4 directions (mean over matrices; random reference 0.18/0.33/0.56):
           small (4.75M, fp)        0.458 / 0.587 / 0.739
           t128x2 ternary, latent   0.624 / 0.820 / 0.922    ternary weights used: 0.459 / 0.646 / 0.799
           t64x2 ternary, latent    0.427 / 0.710 / 0.892    used: 0.310 / 0.552 / 0.768
           t64x2 full precision     0.347 / 0.580 / 0.785
           t32x2 ternary, latent    0.314 / 0.523 / 0.808    used: 0.232 / 0.420 / 0.708
Verdict:   PASS (every trained model >= 0.50 in the top 1/8); prediction WRONG: the tiny models are strongly low-rank,
           not near random. t128x2 puts 82% of its latent energy in 1/8 of its directions (16 of 128). Low rank grows
           with width (t32 0.52 -> t64 0.71 -> t128 0.82), and ternary training leaves the latent weights MORE low-rank
           than full precision does at the same size (t64x2: 0.71 vs 0.58). Energy share is not function preserved,
           so this licenses the factorized-binary training test; it does not predict its result.

## (pre-registered)  02_search  LittleBit-style low-rank binary layers vs ternary at equal wiring budget
Why:       the rank check passed: tiny models are strongly low-rank. LittleBit stores W = s_out*sign(U) diag(s_lat)
           sign(V)^T*s_in: r*(out+in) +/-1 wires per matrix (plus constant multipliers for 3 scale vectors). At the
           same wire count it allows a wider model than dense ternary.
Config:    run_lb.sh. Budgets = the nonzero ternary weights of t32x2_tern (15,472) and t64x2_tern; rank = largest r
           whose wire count fits (d128 x 2 layers: 4,096 wires per unit of rank; e.g. r=3 -> 12,288 for budget 1).
           Arms at each budget, all d128 x 2 layers:
             B   low-rank binary from scratch, 20k steps, lr 1e-3
             C   full-precision t128x2 trained first (20k, lr 1e-3), factors initialised from its SVD (Dual-SVID-style:
                 signs + rank-1 magnitudes), then 10k steps of binary training, lr 5e-4
             C'  same as C but initialised from the ternary t128x2's latent weights (82% of energy in top 1/8)
           Eval: sudoku.py eval, 1000 puzzles, 30 clues, randomized repair <= 100; ternary twins and fp t128x2 alongside.
Metric:    PASS at a budget if any of B / C / C' beats the ternary twin's rand-repair<=100 accuracy by >= 5 points
           (budget 1: t32x2_tern 21.4%; budget 2: t64x2_tern 33.6%). Attention's activation x activation products,
           embeddings and norms are outside the wire count for every arm alike.
Prediction: budget 1 (rank ~3) too low: FAIL; budget 2 (rank ~14) PASS for C' (best-structured source), C close, B
           behind (no init).
Addition (2026-11-19, before any run; from Gemini + NanoQuant, arXiv 2602.06694 / ICML 2026):
           (1) arm B-ann: from scratch with a continuation, tanh(beta x) with beta 1 -> 100 over the first half of
               training, then hard signs (so the subspace forms before the signs lock). Same line as B.
           (2) scale cost: the wire count excludes the three scale vectors, which are constant multipliers. At tiny
               d they are NOT negligible (d128 x 2, r = 3: ~3.9k constant multipliers next to ~12.3k +/-1 wires; a
               constant multiply is a few adders). Reported per run. Fixed now: if any arm passes, the claim
               "factorized beats ternary in WIRES" also requires a follow-up with power-of-two scales (shifts, ~free
               in logic) that still beats the twin by >= 5 points. Until then a pass reads "at equal +/-1 weights".
 Init check on a synthetic rank-16 matrix: the Dual-SVID-style start alone leaves ~75%
           relative error at r = 16, so the binary training steps do the real work.
Result:    ranks r1 = 3 (12,288 wires; 4,120 scale multipliers), r2 = 14 (57,344 wires). rand-repair<=100:
           twins: t32x2_tern 21.2%, t64x2_tern 33.3%; t128x2_tern 49.6%; t128x2 full precision 56.3%.
           r = 3: B 0.0%, B-ann 0.0%, SVD-initialised 0.0%.   r = 14: B 1.9%, B-ann 0.1%, SVD-initialised 3.7%.
           (Eval bug: both SVD arms of a rank got the same key, so only the LAST loaded (C', from ternary latents)
           is shown; C, from full precision, is unreported. Keys are now the run dir names; re-eval in run_lb_diag.sh.)
           Training loss at r = 3 stayed ~1.9 (random 2.2; ternary twin ~1.1). Annealing: a loss spike to 3.7 when
           the soft signs hardened at half-way, and a worse final loss.
Verdict:   FAIL at both budgets, by a wide margin: at 57k +/-1 wires the best factorized model solves 3.7% where the
           ternary twin at ~60k nonzero solves 33.3%. Prediction (pass at r = 14 for C') WRONG. The low-rank energy
           (82% in the top 1/8) did not carry over: binarized rank-14 factors keep almost none of the function.
           Not yet separated: is it the low rank, or binarizing the factors? Diagnostic below (full-precision factors
           at the same ranks). Side result: full precision t128x2 beats ternary t128x2 by 6.7 points (56.3 vs 49.6).

## (pre-registered)  02_search  rank sweep: four routes into low-rank binary vs the ternary curve (ChatGPT: rank scaling)
Config:    run_lb_sweep.sh, after run_lb.sh. d128 x 2 layers, ranks 2/4/8/16/32/64 = 8,192 ... 262,144 +/-1 wires, i.e.
           ~0.02 / 0.04 / 0.08 / 0.17 / 0.33 / 0.67 bits per dense-equivalent weight (dense t128x2 linear weights:
           393,216). Four routes into the same format:
             PTQ-raw     SVD-of-ternary-latents init (Dual-SVID-style), no training at all
             PTQ-scales  same init, then 3k steps training ONLY the scale vectors (NanoQuant's last phase, in spirit)
             QAT         same init, then 10k steps training everything with binary factors (LittleBit-style)
             native      from scratch, 20k steps, tanh -> sign annealing
           Eval: 1000 puzzles, 30 clues, randomized repair <= 100. Ternary reference curve: t32x2_tern (15,472 nonzero,
           21.4%), t64x2_tern (its nonzero count, 33.6%), t128x2_tern (226,939 nonzero, 50.2%); fp t128x2 alongside.
Metric:    a route "beats ternary" if at some rank its accuracy is >= 5 points above the ternary curve at the same
           wire count (linear in log(wires) between neighbouring ternary points; below 15,472 wires it must beat
           t32x2_tern's 21.4% by 5 with fewer wires). Same power-of-two-scale follow-up rule as above for any wiring claim.
           Descriptive: accuracy vs rank per route (where each route saturates; whether PTQ catches up to QAT with rank).
Prediction: QAT best at low rank; native catches up by r = 16-32; PTQ-raw poor below r = 32; PTQ-scales recovers much
           of the gap; QAT beats the ternary curve somewhere in r = 8-32.
Result:
Verdict:

## (pre-registered)  02_search  diagnostic: low rank or binarization?
Config:    run_lb_diag.sh: ranks 3 and 14 with FULL-PRECISION factors (same U, V, scales, no signs), (a) initialised
           from the ternary t128x2's latents + 10k steps, (b) from scratch 20k steps; plus the re-eval with unique keys.
Metric:    descriptive. If full-precision rank 14 reaches >= 30% while binary rank 14 stays < 5%, binarizing the factors
           is the culprit (LittleBit's tricks - residual path, longer training, distillation - would be the next try).
           If full-precision rank 14 is also < 10%, the rank itself is too low for this task at d128 (then the
           sweep's higher ranks are where to look).
Prediction: full-precision rank 14 lands ~30-45% (low rank is fine, binary factors are the problem).
Result:
Verdict:

## Note  2026-11-20  faithfulness of the low-rank binary tests so far
The run_lb.sh / run_lb_sweep.sh / run_lb_diag.sh arms are "LittleBit-SHAPED, simplified": same factorized form, three
scales and Dual-SVID-style init as the paper, but WITHOUT its residual path, SmoothSign gradients (sign forward,
tanh'(100x) backward), distillation from the full-precision teacher (output KL + 10 x hidden-state MSE), or plain Adam
(we used AdamW with weight decay, which drags the factors toward zero and flips signs). LittleBit-2's rotation
(Joint-ITQ) and NanoQuant's ADMM / Hessian / block reconstruction were never implemented. Their failures are failures
of the simplified recipe and do NOT refute the papers. The paper's smallest model is OPT-1.3B, where 0.1 bpw gives
53.76 perplexity: degradation at small scale is visible even there.

## (pre-registered)  faithful LittleBit QAT, two rulers (Sudoku for continuity, LM perplexity = the papers' metric)
Code:      lib/littlebit.py (primary + residual binary paths splitting the rank, Dual-SVID init of both, SmoothSign
           k = 100), distillation only (KL + 10 x per-layer hidden MSE), Adam no weight decay, cosine with 2% warm-up.
           Control everywhere: a TERNARY student trained by the same distillation from the same teacher.
A Sudoku:  02_search/run_lb_faithful.sh. Teacher fp t128x2 (56.3%). LittleBit students at ranks 3/14/32/64
           (12,288 / 57,344 / 131,072 / 262,144 binary weights; FP16 scales reported); distilled ternary students of
           t128x2 (from the same teacher) and t64x2 (from fp t64x2, 48.1%). 20k steps each. Eval: rand-repair <= 100.
           Line (unchanged from the simplified test): a LittleBit student beats the ternary twin at equal-or-fewer
           binary weights by >= 5 points: rank 3 vs t32x2_tern (21.2%); rank 14 vs the better of t64x2_tern and
           t64x2_kdtern. Same power-of-two-scale rule for any wiring claim.
B LM:      01_unified_menu/run_lm_lb.sh. Teacher: the 5M code LM (runs/code_lm, CORE data). LittleBit at 0.3 / 0.55 /
           1.0 bits per weight counting FP16 scales as the paper does (0.1 is attempted; at d = 256 the scales alone may
           exceed it, which is itself a small-model finding); ternary student (1.58 bits). 6k steps, batch 32 x 256.
           Metric: held-out perplexity on CORE val. Line: LittleBit at 1.0 bpw within 10% of the ternary student's
           perplexity (relative) = "the paper's compression holds at 5M"; also report the ratio to the teacher at each bpw.
Prediction: A: rank 3 still fails; rank 14 closes much of the gap but stays below the twins; 32-64 reach the twins'
           level only at 2-4x their weight count. B: 1.0 bpw within 10% of ternary; 0.3 bpw > 1.5x teacher perplexity.
Result:
Verdict:

## (pre-registered)  06_repair_moe  does a small MoE repair as well as a dense model? (Gemini via Wick, 2026-11-21)
Why:       Hardware plan B. Wire only the checker, violation encoder and retry controller into logic; keep the model in
           URAM (KV260: 64 x 288 Kb URAM ~ 18.9 Mb, so ~3.5M INT4 weights after overheads). A MoE does fewer MACs per
           pass, so it is faster IF its repairs are as good. That "if" is the whole bet and is what this tests.
           Nothing here touches Verilog; it is run on the 3080 first.
Rulers:    A  random 3-SAT, n = 40 variables, m = 170 clauses (ratio 4.25, near the phase transition), kept only if
              satisfiable (pycosat). B  graph 3-colouring, 50 nodes, mean degree near the colourability threshold, kept
              only if colourable. Both have complete checkers that are a single layer of comparators in hardware and
              emit the exact violation bitmask. Train/val/test instances disjoint; test = 1,000 per ruler.
Task:      Repair loop. State = current assignment + violation bitmask (unsatisfied clauses / clashing edges). Each pass
           the model proposes one flip (SAT) or one recolour (colouring); checker runs; repeat up to B = 5n passes from a
           random start. Training target: moves toward the nearest known solution (several solutions per instance from
           the solver; nearest by Hamming distance).
Arms:      Same trunk (attention over variable and clause/edge tokens), same steps, same data, same eval budget. EVERY
           arm sees the violation bitmask as input, and every neural arm samples its move (temperature 1), so no arm
           is blind or deterministic.
           0  dense, ~0.8M params (matched to the MoE's ACTIVE size)
           1  dense, ~3.5M params (matched to the MoE's TOTAL size)
           2  MoE, ~3.5M total / ~0.8M active, 16 FFN experts, top-1, router reads the state
           3  arm 2 + violation-routing: router also gets a direct summary of WHICH constraints broke
           4  arm 3 + router jitter: on a failed or repeated state, noise is added to the router scores (the software
              version of an LFSR), so the retry tends to go through a different expert
           5  WalkSAT (SAT) / min-conflicts (colouring), noise p = 0.5, no parameters, same move budget
Metrics:   Primary: solve rate within B passes on test. Secondary: verified solutions per modelled millisecond, using an
           ESTIMATED KV260 latency: passes x (active MACs / 256 lanes + 40 cycles per layer) at 200 MHz; WalkSAT and
           min-conflicts counted at 4 cycles per move. The 256-lane / 200 MHz figure comes from a KV260 URAM build
           Gemini cites (Ayles, Aug 2026) that I could NOT verify; it is a modelling constant, not a measurement.
Lines:     L1 routing does something: best of arms 2-3 >= arm 0 + 5 points solve rate (both rulers).
           L2 the MoE is worth it: best MoE arm >= 1.5x arm 1 in solutions per modelled ms, AND within 5 points of arm 1
              on solve rate.
           L3 violation-routing: arm 3 >= arm 2 + 3 points. L4 jitter: arm 4 >= arm 3 + 3 points.
           L5 a neural core is worth it at all: best neural arm beats arm 5 in solutions per modelled ms.
           Readout: MoE ~ arm 0 = routing does nothing (kill). Between 0 and 1 = let L2 decide. >= arm 1 = clear win.
Prediction: L1 passes narrowly; MoE lands between the dense arms; L2 fails narrowly; L3 passes on SAT; L4 uncertain;
           L5 fails by a wide margin (WalkSAT is very strong on random 3-SAT near the threshold). If L5 fails, the MoE
           question is still answered, but these rulers are not where a neural core earns its keep.
Amendment 1 (2026-11-21, before any code exists; pass lines L1-L5 unchanged):
           Rulers: random 3-SAT and plain colouring are DROPPED (single-flip local search is too strong there). New:
              A  mixed 3-SAT + XOR parity clauses (Tseitin-style chains; hostile to single-flip search, and not solvable
                 by Gaussian elimination alone), complete checker = XOR trees + OR gates.
              B  quasigroup completion (Latin squares with holes, order 9-12, near the hardness peak), checker = row and
                 column uniqueness; arm 5 here is domain-level min-conflicts WITH swap moves, not CNF WalkSAT.
           Moves: each pass proposes a FULL new assignment (every variable / cell may change), not one flip. Reason:
              learned per-flip policies still lose to WalkSAT on wall-clock (Yolcu & Poczos 2019 and later); a neural
              pass only pays for itself if it makes coordinated multi-variable repairs.
           Target: proximal target (Daimi, arXiv 2611.22737): each pass is trained toward the correct answer nearest
              to ITS OWN INPUT draft, found by a CPU solver started from that draft. A fixed stored answer is known to
              fail when there are many answers (2.5% vs 98.8% solved on multi-answer Sudoku with a 1.7M looped net).
              Optional stage 2: fine-tune on the model's own shortest verified runs.
           Latency model: anchored to Ayles' kev-gpt (github.com/MichaelAyles/kev-gpt): 3.16M INT4 weights in URAM,
              256 lanes at 200 MHz, ~10.4k cycles (~52 us) per single-stream token AS REPORTED BY GEMINI from his
              write-up; I could not open the write-up myself. Per pass = active MACs / 256 + 1k cycles overhead.
              Still an estimate.
           MoE layout: one dense layer + one shared expert + routed experts, ~20-30% active (the window where MoE beat
              equal-resource dense at 100M-2B scale, arXiv 2506.12119; nothing published below 10M).
Result:
Verdict:

## Note  2026-11-21  PIVOT: the speed wall in Buffalo (github.com/Techburst36/Buffalo @ 4e72850)
Goal: 10-30x decode speed for NVMe-streamed models on the desktop (3080 10 GB, 5800X, 16 GB RAM, NVMe ~2.95 GB/s
measured). Targets: Llama-3.3-70B Q4_K_M dense (10.86 s/tok baseline) and gpt-oss-120b MXFP4 MoE (0.96-1.11 s/tok;
1,250 MiB/tok at 1,392 MiB/s, 23.1% cache hits, VRAM unused). Code is written by Gemini 2 in Buffalo; lines live here.
Already in Buffalo and MEASURED (do not re-claim): --ngram (= our m4 copy rule) and --mtp do NOT win on streamed MoE:
97% of the extra bytes are the widened verify batch waking more experts. Also present: route-ahead, cache-aware
dropping and substitution, decayed-frequency cache, a routing-trace replay with a Belady bound.
Shelved: KV260 / exp 06 (science only). Kept: free store copying, checker-gated whole-job escalation.
Quality rule for every LOSSY lever (fixed now): HumanEval + MBPP (~1.1k problems), greedy, paired against the giant's
own greedy on the same problems: (a) within 2 points overall, AND (b) gap retention >= 80% on the problems the giant
solves and the drafter/small model fails, AND (c) report the share of output tokens the giant produced or approved.
Lossless levers need no quality test but must pass Buffalo's own gates.

## (pre-registered)  speed L0a  VRAM expert tier for gpt-oss-120b (fix the --gpu-layers 99 OOM)
Config:    gpt-oss-120b, --moe-stream --io-backend io_uring, dense backbone on CUDA, --device-cache-mb as large as fits;
           same prompt, 256 greedy tokens, 3 runs each, warm page cache state recorded.
Metric:    tok/s vs the 4e72850 baseline (median of the same 3-run protocol), plus bytes/token and combined hit rate.
Line:      PASS if >= 1.5x tok/s with byte-identical output to the CPU-only run.
Prediction: 1.5-2.5x (more cache, attention/dense off the CPU).
Result:    (64 tokens, same prompt; first config: dense on CUDA, --device-cache-mb 2048, --cache-mb 3072.) OOM fixed (bare
           tensor-override regex). 1.226 s/tok (0.816 tok/s) vs CPU-only 1.034 (0.967): 0.84x. Flash 0.836 -> 0.724 s/tok
           (1,379 -> 1,535 MiB/s), NVMe read 1,153.8 -> 1,111.4 MiB/tok (-3.7%). Compute 0.117 -> 0.430 s/tok. Hits: 31.1% RAM
           -> 27.9% VRAM + 12.2% RAM (the two caches held mostly the same experts). 6,650 device-cache misses, all uploaded
           (0 computed on the CPU): 83.8 GiB H2D = 1.31 GiB/tok at ~4.2 GiB/s effective. Output differs by a few words
           ("(experts)" -> "(the \"experts\")").
Verdict:   FAIL on both lines (0.84x; not byte-identical). Cause: every VRAM-cache miss was uploaded over PCIe inside the
           compute phase (+313 ms/tok), and a 2 GiB VRAM cache smaller than the RAM cache duplicated it. Line flaw noted:
           "byte-identical to CPU-only" cannot hold for ANY CPU->GPU move (summation order; Buffalo's own mtp.md shows a
           batch-width change alone flips greedy text). The line is not moved; follow-ups use the fair exactness test below.
           Also: 4.2 GiB/s H2D is far below the 3080's PCIe 4.0 x16 link (~25 GB/s); pinned host buffers are a lead.

## (pre-registered)  speed L0a-2  GPU backbone without expert uploads, and a full-size VRAM tier
Config:    same model, prompt, 64 and 256 tokens, 3 runs each; dense backbone on CUDA in every arm.
           A  --device-cache-mb 0 --cache-mb 6144          (GPU dense, experts computed on CPU from RAM: zero H2D)
           B  --device-cache-mb 5500 --cache-mb 6144       (big VRAM tier)
           B' as B with --device-cache-cpu-share 1          (misses computed on the CPU, never uploaded)
           Watch: peak RSS and swaps (16 GB box); if swaps > 0 the arm is re-run at --cache-mb 5120 and reported as such.
Exactness (fair version, fixed now): a CPU-only run and each GPU arm are scored by --ppl on the same 2k-token text;
           GPU arms must be within 0.5% perplexity of CPU-only. Text differences are reported, not judged.
Line:      PASS if the best arm >= 1.5x CPU-only tok/s (median of 3, 256 tokens) and meets the exactness test.
Prediction: A ~1.1-1.3x (frees host RAM for cache, compute stays CPU-side); B < A unless its VRAM hit rate > ~50%
           (every miss still uploads); B' best of the three if the CPU share works as documented: ~1.3-1.6x.
Result (provisional: 64 tokens, 1 run; the verdict needs 256 x 3):
           B  0.940 s/tok (1.064 tok/s, 1.10x CPU-only). NVMe read 760.3 MiB/tok (-34.1%), flash 0.524 s/tok at 1,450 MiB/s.
              Hits 49.5% VRAM + 12.7% RAM (~55.9% combined). Compute 0.340 s/tok: 4,653 misses ALL uploaded, 917 MiB/tok
              H2D at ~4.0 GiB/s (+223 ms/tok, 71% of the I/O saving given back). Prefill 17.3 -> 43.5 s (ubatch > 8:
              0% VRAM hits, 20.1 GiB H2D).
           B' NOT RUNNABLE: Buffalo's validation refuses --device-cache-cpu-share with --moe-stream (docs/backends.md:
              "over streamed experts the host half would read the streamer's slots, and no gate covers that yet").
           A  pending.
Amendment (before A's result): B' is replaced by two engineering arms, each its own change with Buffalo's gates:
           C  pinned (page-locked) host staging for device-cache uploads: 4.0 GiB/s is far below PCIe 4.0 x16 (~25 GB/s).
              Worth keeping if H2D rate >= 2x and B's s/tok drops >= 10%. Note: WSL2 may limit pinned allocations.
           D  streamed CPU share: compute VRAM-cache misses on the CPU from the slot the streamer just filled (the expert
              is already in host RAM), never uploading them; needs a new gate (bytes equal to the resident placement's).
              Optional companion: an EXCLUSIVE RAM cache (no copy of experts already in VRAM) to lift the combined hit rate.
           Line for C and D unchanged: >= 1.5x CPU-only at 256 tokens, ppl within 0.5%.
           Prediction: D ~0.65-0.70 s/tok (~1.5x, right at the line); C alone ~0.80-0.85 s/tok; exclusive caching +3-8
           points combined hit rate (from the gpt-oss replay curve).
Result (2026-11-22, after the BIOS update + DF C-states off + PCIe ASPM off; 256 tokens x 3, medians; 0 swaps):
           CPU-only (cache 3 GiB)      0.583 s/tok (1.72 tok/s)  compute 0.136  mgmt 0.040  flash 0.404 @ 2,742 MiB/s
                                       1,107.8 MiB/tok, 37.4% hit, peak RSS 7.0 GiB
           A  (GPU dense, RAM 6 GiB)   0.631 s/tok (0.92x)       compute 0.258  mgmt 0.063  flash 0.312 @ 2,556 MiB/s
                                       797.2 MiB/tok, 53.8% hit, peak RSS 8.4 GiB
           B  (GPU dense, VRAM 5.5 +   0.582 s/tok (1.00x)       compute 0.260  mgmt 0.044  flash 0.276 @ 2,777 MiB/s
               RAM 6 GiB)              767.2 MiB/tok, RAM hit 15.5% (VRAM hit not captured), peak RSS 8.5 GiB
           Perplexity check did not run: the 2,973-token text exceeds -c 2048 (script error). Moot for this verdict.
Verdict:   FAIL (A 0.92x, B 1.00x vs 1.5x). Arm A isolates the cause: with ZERO expert uploads, putting the dense backbone on
           the GPU still raises compute 0.136 -> 0.258 s/tok (+122 ms). Per-layer CPU<->GPU hand-offs (36 layers, WSL2)
           cost more than the small dense matmuls they move. On this box the 3080 is a net loss for gpt-oss decode.
           Big side finding (not pre-registered; needs one confirmation): the SAME CPU-only command went from 1.034 to
           0.583 s/tok and flash from ~1,380 to ~2,740 MiB/s after the BIOS changes. Different token counts (64 vs 256),
           but the I/O rate is directly comparable: the MoE read path now runs at the dense path's ~2.9 GB/s. Likely cause:
           NVMe link power states (ASPM) or DF C-states. This also closes L0b's question (ratio now ~0.93): no ring-slot
           port needed.

## (pre-registered)  speed L0a-3  CPU-only with the larger RAM cache (the arm L0a-2 left out)
Config:    CPU-only, --cache-mb 6144 (and 7168 if peak RSS stays < 10 GiB), otherwise identical to L0a-2's CPU arm.
           Also re-run the CPU 3 GiB arm once with -n 64 to confirm the BIOS effect against the 4e72850 baseline (1.034).
Metric:    s/tok median of 3 at 256 tokens; byte-identical text to CPU 3 GiB expected (same path, only cache size).
Line:      PASS if >= 1.5x the ORIGINAL 4e72850 baseline (<= 0.689 s/tok) AND >= 1.1x today's CPU 3 GiB (<= 0.530 s/tok).
Prediction: ~0.50 s/tok (flash ~0.31 + compute 0.136 + mgmt ~0.06): passes both; ~2.0x over the original baseline.
Result:    CPU-only, cache 6 GiB, 256 tokens: 0.536 / 0.513 / 0.499 s/tok, median 0.513 (1.95 tok/s). 800.8 MiB/tok
           (-28% vs 3 GiB), 53.6% hit, compute 0.133, mgmt 0.061, flash 0.318 @ ~2,500 MiB/s. Peak RSS 9.55 GiB, 0 swaps.
           Runs got faster in order (warming), so the median is mildly optimistic for a cold start.
           BIOS confirmation at the original protocol (cache 3 GiB, 64 tokens): 0.600 s/tok vs 1.034 at 4e72850, with
           IDENTICAL bytes (1,153.80 MiB/tok) and flash 2,745 vs 1,379 MiB/s: same work, read twice as fast. Confirmed.
           Text identity vs the 3 GiB arm was not checked (only the summary lines were captured).
Verdict:   PASS on both lines: 2.02x the original baseline (line 1.5x) and 1.14x today's CPU 3 GiB (line 1.1x). Prediction
           correct. Of the 2.02x, ~1.72x is the BIOS change and ~1.17x the bigger cache. Best known config for gpt-oss-120b
           on this desktop: CPU-only, --cache-mb 6144. Next: 7168 (RSS headroom ~2.4 GiB under WSL's 12 GB cap).

## (pre-registered)  speed L0b  MoE read path at the disk's ceiling
Config:    run tools/bmoe-iobench IMMEDIATELY after a gpt-oss decode (same thermal state), 4 MiB and 1 MiB reads, 1-8 lanes.
Metric:    engine flash MiB/s during decode / same-state iobench ceiling.
Line:      if the ratio < 0.7, port the dense path's pre-faulted ring slots to the MoE path; that fix PASSES if flash
           MiB/s rises >= 1.3x with byte-identical output. If the ratio >= 0.7, the gap is thermal/device: no fix.
Prediction: ratio ~0.5; the fix gains 1.3-1.8x on flash time.

## (pre-registered)  speed 0A  dense verification cost curve (Llama-3.3-70B)
Config:    one decode step evaluated at K = 1, 2, 4, 8, 16, 32, 64 positions (verify-shaped batch), current flags.
Metric:    time(K) / time(1); K* = largest K with ratio <= 1.25. Descriptive, no pass/fail.
Prediction: NOT flat: the 57-token prefill took ~6x one sweep, so K* ~ 8, set by CPU compute. If K* < 4, moving the
           streamed layers' compute to the 3080 is a prerequisite for any dense drafting.
Result (2026-11-22, post-BIOS; prefill of K tokens used as the verify-shaped pass; --dense-stream --dense-cache-mb 5120
           --gpu-layers 12; one run each; real token counts incl. template):
           K = 2: 12.54 s | 5: 12.27 | 9: 12.39 | 17: 12.61 | 33: 15.03 (1.21x) | 65: 21.24 s (1.71x)
Verdict:   Prediction WRONG, in the good direction: the curve is flat to ~17 tokens and K* (ratio <= 1.25) = 33. The old
           57-token prefill (65.7 s) was pre-BIOS and is superseded. One sweep can check ~16-32 drafted tokens for the price
           of one, so dense speedup is limited by ACCEPTANCE, not by verification cost: x accepted tokens per sweep ~ x-fold
           speedup up to ~16. P1 (dense drafter shootout) is worth building; cap draft length at 16-32.
           Caveats: single runs; prefill is a proxy for a verify pass (same batch shape, may differ in cache admission).

## (pre-registered)  speed 0B  expert-union capping (gpt-oss-120b, then Qwen3-30B-A3B)
Step 1:    trace replay (free): record routing for 256 decode tokens; for blocks of K = 4/8/16 consecutive tokens,
           unique experts per layer and bytes per block uncapped and capped at B = 1.25k / 1.5k / 2.0k (k = top-k) by
           summed routing mass, with and without a residency bonus. Descriptive.
Step 2:    implemented in router_hook.cpp, only for caps whose replayed bytes/token beat 1-token decode.
Line:      kill-switch: if B <= 1.5k loses > 3 points pass@1 or fails the lossy quality rule, MoE block verification is
           dropped (back to non-speculative MoE levers).
Prediction: uncapped K = 8 blocks touch >= 3x the unique experts per layer of one token; B = 1.5k keeps quality on
           code; capped blocks beat AR on bytes per accepted token only if acceptance >= ~3.
Variant P (parallel attempts; Wick's expert-batching idea, added 2026-11-22 before any trace exists): B independent
           attempts at the SAME prompt (temp 0.8, seeds 1-8, 128 decode tokens, gpt-oss-120b top-4 and one code prompt),
           decoded side by side, read each shared expert once. Replay with experiments/speed/route_overlap.py streams.
           Metric: unique experts per layer at B = 1, 2, 4, 8 vs no-sharing (B x 4) and random (128(1-(1-4/128)^B)).
           Line: parallel attempts are worth building if B = 8 needs <= 3.0x the expert bytes of one attempt (no cache).
           Prediction: ~4-5x at B = 8 (same-prompt streams overlap more than random, ~7.0x, but not 3x).
Prior from archived traces (descriptive, 2026-07-15 phone runs, ONE stream, consecutive-token blocks, no cache):
           gpt-oss-120b top-2: K = 8 block touches 10.3 unique experts/layer (no-sharing 16, random 15.2) = 5.1x the
           bytes of one token; K = 16: 8.1x. Qwen3-30B top-6: K = 8 = 4.0x, K = 16 = 5.5x. So an 8-token verify on
           gpt-oss must accept > ~5 tokens per sweep just to break even on expert bytes (before cache hits), which fits
           Buffalo's measured n-gram/MTP losses.
Result (2026-11-22, desktop, gpt-oss-120b top-4, code prompt, cache 6 GiB; replay counts ignore the cache):
           Step 1 block (greedy, 256 tokens): unique experts/layer K = 2: 7.00, 4: 11.96, 8: 19.84, 16: 30.75
              (random 7.88 / 15.27 / 28.71 / 50.98). An 8-token block reads 4.96x the expert bytes of one token; K = 16: 7.7x.
           Variant P (8 seeds, temp 0.8, 128 shared steps): B = 2: 7.82, 4: 13.61, 8: 23.47 (random 28.71).
              8 parallel attempts read 5.87x the expert bytes of one attempt.
Verdict:   Step 1 prediction (>= 3x at K = 8) CONFIRMED: 4.96x. Variant P FAILS its line (5.87x vs <= 3.0x); prediction
           (4-5x) wrong, worse than predicted. Surprise: parallel attempts overlap LESS than consecutive tokens of one stream
           (23.5 vs 19.8 at 8): routing locality is mostly temporal (neighbouring tokens), not "same prompt, same step".
           Implications: (1) lossless speculation on gpt-oss must accept > ~5 tokens per 8-token sweep to break even on
           expert bytes before cache hits; small drafters rarely do on general text. (2) A cap of 1.25k-2.0k (5-8
           experts/layer for an 8-token block, from 19.8) is a ~60-75% cut of the union: likely a large quality hit, so
           step 2 is low priority. (3) Parallel attempts save ~27% bytes per attempt (5.9x for 8): modest, not a build.
           MoE path on this model: non-speculative levers first (cache size/policy, cold experts at lower bits, the
           ladder's lossy rungs).


## (pre-registered)  speed P1-dense  lossless drafter shootout on Llama-3.3-70B
Arms:      baseline AR; --ngram / store (m4 rule, prompt + session); Llama-3.2-1B Q4 resident draft model (same
           tokenizer); store-first with fallback to the 1B when the store's match < 4. Draft length capped at 0A's K*.
           VRAM held equal (GPU layers traded for the drafter where needed, reported).
Rulers:    HumanEval + MBPP prompts (cold) and a repair slice (prompt includes the failed attempt + traceback);
           plus 20 prose prompts.
Metric:    accepted tokens per sweep and wall-clock tok/s, per slice.
Line:      PASS if the best arm >= 2.0x baseline wall-clock on the code slices. Store vs fault-localized store
           (no copying inside traceback-flagged lines) reported on the repair slice: worth keeping if >= +10% tok/s.
Prediction: store ~1.3-1.8x on cold code, ~2-3x on repair; 1B drafter ~2-2.5x on code, ~1.5x on prose; hybrid best.
Amendment 1 (2026-11-22, before any P1 code; line unchanged; full spec in experiments/speed/P1_BRIEF.md):
           Arms now: base; ngram (--draft 32 --ngram-min-match 2); draft-1b (Llama-3.2-1B, cumulative-confidence stop,
           tau 0.10, cap 32); hybrid (ngram first, 1B fallback, lazy KV catch-up). -n 128. Prompts fixed: 8 HumanEval
           (first 8), 4 edits + 4 repairs, 6 prose. Exactness gate: identical to base at temp 0, or first divergence on
           a near-tie (target top-2 logit gap < 0.05), else the arm's numbers do not count. Fault-localized store moved
           to a later follow-up.
Gates (2026-11-22, Neon, commits eb2644e..2d1ccba on m4-speed-wall, zero llama.cpp diffs):
           G1 tokenizer parity PASS (vocab 128256, bos/eos/eot match; mismatch refused at load).
           G2 VRAM: FAIL at --gpu-layers 12 (256 MiB headroom, +72 MiB Windows shared spill); PASS at 11 (726-737 MiB
              headroom, no spill). G4 ctest 43/43 PASS incl. hybrid lazy catch-up test (matches full prefill, max diff 0).
           G3 identity (-n 64, gl 11): edit prompt IDENTICAL for draft-1b and hybrid (min base gap 1.51). Prose: both
              diverge at step 5 on a 0.066 gap (just above 0.05). Controls show it is batch-width FP drift, not a bug:
              base --ubatch 1 (no drafter at all) flips the same token; --draft 1/2 shift the gap by -0.005/-0.025.
           Seen in passing (gate runs, NOT the P1 verdict): edit prompt, 64 tokens: draft-1b 1.293 s/tok and hybrid
              1.305 s/tok vs base 10.772 (~8.3x), 7 sweeps for 64 tokens.
Amendment 2 (2026-11-22, before the P1 matrix; line unchanged):
           (a) Each arm runs at ITS best fitting placement: base and ngram at --gpu-layers 12 (no drafter in VRAM),
               draft-1b and hybrid at 11 (G2). Headline speedups are vs base at 12, so the baseline is not handicapped.
               Base at 11 also runs on 4 prompts (2 code, 2 edit) to report the like-for-like ratio and the cost of
               the lost layer. (Revised the same day on Gemini's point, still before any matrix run.)
           (b) Near-tie rule: a first divergence with base gap < 0.05 passes automatically; 0.05-0.15 passes only if a
               no-speculation control (base --ubatch 1, or --draft 1/2 with zero rollbacks) reproduces the same flip;
               otherwise, and always above 0.15, it is a bug and the arm's numbers do not count. Reported per prompt.
Pilot (2026-11-22, NOT the full P1: one code-EDIT prompt, 109-token prompt, 64 greedy tokens, one run each):
           baseline 10.190 s/tok (0.098 tok/s); --ngram --draft 8: 3.839 s/tok (0.260 tok/s) = 2.65x.
           2.67 tokens per verify sweep (24 sweeps for 64 tokens); drafted on 7 of 24 steps (29%), 40/51 drafts accepted
           (78%), i.e. ~6.7 tokens per drafted sweep; the other 17 sweeps decoded plainly. Drafting cost ~0 s/token.
           Reading: on dense streaming the copy rule works exactly as 0A predicted; the limit is COVERAGE (71% of sweeps had
           no match), not acceptance or verify cost. Levers: a lower --ngram-min-match, a draft cap above 8 (0A is flat to
           ~17-33; the cap of 8 is a code limit, "an evidence boundary"), and a resident drafter for unmatched steps.
           Output identity: CHECKED, identical text (diff shows only telemetry lines). Flash read 1,977 -> 763 GB.
           --ngram-min-match 2 (same prompt, one run): 3.441 s/tok = 2.96x baseline; 3.05 tokens/sweep; 43/52 accepted
           (83%); still 7 of 21 steps drafted. 52 drafts over 7 drafted steps = ~7.4 per step, i.e. drafts mostly hit the
           cap of 8: the --draft cap is binding on copy steps. Raising it (0A flat to ~17-33) is the next cheap lever.
           CORRECTION: --draft 32 runs only because Wick patched draft_max_limit 8 -> 64 in core/include/bmoe/config.h
           (local, uncommitted at the time). This IS a code change. Same prompt, 64 tokens, one run each:
             draft 32, min-match 3: 3.530 s/tok = 2.89x; 3.05 tok/sweep; 43/78 accepted (55%); drafted 4 of 21 steps
             draft 32, min-match 2: 3.096 s/tok = 3.29x; 3.56 tok/sweep; 46/79 accepted (58%); drafted 4 of 18 steps
           Best lossless so far: 3.29x (0.098 -> 0.323 tok/s). Longer drafts take bigger bites on copy stretches (~11.5
           accepted per drafted sweep) at a lower acceptance rate, which costs little because the verify curve is flat.
           Now 14 of 18 sweeps are plain single-token steps (the NEW text: the type hints): the remaining ceiling on this
           prompt is set by steps the store cannot draft. That is the resident drafter's job (1B, same tokenizer).
           Caveat: -n 64 likely truncates the function; a 128-token run would include more copy-heavy body.

## (pre-registered)  speed P1-moe-pilot  --ngram draft width on gpt-oss-120b (same edit prompt; Gemini's sweep)
Config:    CPU-only, cache 6 GiB, greedy, -n 128; --ngram --ngram-min-match 2 at --draft 4 / 8 / 16 / 32 vs no drafting.
Metric:    s/tok, MiB/tok, tokens per sweep. Descriptive pilot; one run each.
Prediction (from 0B: an 8-token block reads ~5x the expert bytes of one token): drafting helps only where acceptance is
           very high (verbatim copy) and short drafts win: draft 4 ~1.0-1.3x, draft 8 ~1.0x, 16 and 32 SLOWER than
           baseline (MiB/tok rises with width). gpt-oss may spend tokens in its reasoning channel before copying, which
           would shrink every gain.
Result (2026-11-22, one run each, 128 tokens):
           base      0.522 s/tok (1.91 tok/s)  832.8 MiB/tok  47.7% hit
           draft 4   0.578 (0.90x)  988.8 MiB/tok  45.8% hit  1.21 tok/sweep  22/60 accepted (37%)  drafted 15/106 steps
           draft 8   0.674 (0.77x) 1227.9 MiB/tok  43.1% hit  1.22 tok/sweep  23/112 (21%)
           draft 16  0.797 (0.65x) 1503.5 MiB/tok  39.2% hit  1.22 tok/sweep  23/179 (13%)
           draft 32  0.895 (0.58x) 1703.6 MiB/tok  37.9% hit  1.22 tok/sweep  23/268 (9%)
Verdict:   Every width is SLOWER. Prediction right on direction and on 16/32, too optimistic on draft 4 (0.90x, not 1.0-1.3x).
           Bytes per token climb with width (+19% at 4, +105% at 32), and rejected drafts also push hot experts out of the
           cache (hit 47.7 -> 37.9%). Only ~23 tokens ever got accepted: gpt-oss spent most of the 128 tokens in its
           reasoning channel, where the prompt has nothing to copy. Same conclusion as Buffalo's own n-gram study and 0B:
           on gpt-oss, n-gram drafting stays OFF. Dense and MoE now behave as the physics said: 3.29x vs 0.58-0.90x.
Closure run (256 tokens, --ngram-min-match 5; my prediction before it: draft 4 ~0.95-1.05x, draft 8 slightly < 1):
           base 0.512 s/tok (867.7 MiB/tok, 48.9% hit); draft 4: 0.569 (0.90x), 37/78 accepted (47%), drafted 20/219 steps,
           973.1 MiB/tok; draft 8: 0.635 (0.81x), 40/136 (29%), 1,105.3 MiB/tok. Prediction too optimistic again. Even
           the strict gate stays below the ~45-60% break-even acceptance on this model. MoE n-gram drafting: CLOSED.

## (pre-registered)  speed LADDER  speed vs quality frontier, and time to a VERIFIED answer (Wick's idea, 2026-11-21)
Idea:      on tasks with a checker, a lossy setting is a verifiable bet: keep the answer if the tests pass, else escalate
           to a slower, more exact setting (cascade take 3 generalised: whole jobs, complete check, clean restart).
           E[T(s)] = (t(s) + c) / p(s) for one setting; a ladder pays each rung's cost weighted by the chance of reaching it.
Rulers:    HumanEval+ and MBPP+ (EvalPlus). VISIBLE checker = the original base tests (used to accept / escalate);
           HIDDEN judge = EvalPlus's extra tests (never used to accept). Greedy, one attempt per rung.
Knobs (rungs, fastest to exact):
           dense: Llama-3.3-70B IQ2_XS / Q3_K_M / Q4_K_M (current) [+ P1's best lossless drafter on every rung]
           MoE:   gpt-oss-120b top-2 / --drop-cold-experts 1.0 / 0.75 / exact top-4 (MXFP4 is native: no "full" rung)
Stage 1 (map the curves fast): Qwen3-30B-A3B (MoE knobs) and a 32B dense coder at the same quant rungs, all 164 HumanEval+
           problems + a fixed 200-problem MBPP+ subset per rung. Stage 2: only the 2 best rungs per family on gpt-oss-120b
           and Llama-3.3-70B, plus the exact rung. Compute budget stated before each stage; if Stage 2 would exceed ~48 h
           of machine time, it runs on HumanEval+ only.
Metrics:   per rung: t (s/attempt), p_visible, p_hidden, false-accept rate (passes visible, fails hidden).
           per policy: E[time to a visible pass], hidden pass rate of what it accepted, giant's share of accepted answers.
           Policies compared: exact only; best single rung; best 2-rung ladder (fast rung -> exact); 3-rung ladder.
Lines:     a policy is ADMISSIBLE only if its hidden pass rate is within 2 points of exact-only (paired, same problems)
           AND false accepts are not above exact-only's by > 2 points.
           PASS if the best admissible policy reaches a visible pass >= 2x faster (mean time per problem) than exact-only.
           Descriptive: the speed/quality Pareto curve per family, and where each knob's quality cliff sits.
Prediction: Q3 rung ~1.2x faster at -2 to -5 points; IQ2 falls off the cliff on the 70B (> -10); MoE top-2 ~1.5x faster
           at -3 to -8; the 2-rung ladder is admissible (failures escalate) and gains 1.3-1.8x; the 2x line is reached
           only on top of a lossless drafter. Retrying the SAME rung adds little (attractors), so no same-rung retries.

## (pre-registered)  08_parallel_dsl  a parallel refiner over DSL slots vs autoregressive + repair (Wick's idea, 2026-11-22)
Idea:      NCM-style models are fast and good at constraint grids but bad at raw Python (independent parallel sampling
           breaks syntax). Put the code in a typed DSL with a fixed slot grid that lowers to valid code by construction,
           and refine all slots in parallel with a checker between passes: code generation becomes Sudoku-like.
           Scope: this tests DSL-expressible programs only. How much real Python a DSL covers is a separate question (08b).
Testbed:   exp 03's typed list DSL (16 list ops, 7 reducers), programs of <= 5 ops (MAX_OPS = 5, grid of 6 slots incl.
           END/PAD), 5 visible examples = checker, 10 hidden tests = judge (never used at selection). Same train/test split.
Baselines (already measured, 4.8M AR): greedy 54.3%; repair <= 100 on visible tests 74.2% (median 16 decodes);
           visible-check N = 64 73.5%; hidden-test ceiling at N = 64 85.2%.
Model:     ~4.8M bidirectional transformer over [encoded examples ; current draft of all slots ; checker features
           (pass/fail per visible example; the checker knows only the examples, never the true program)]. One forward pass outputs a
           distribution for EVERY slot; slots are sampled in parallel (temperature 0.7). Start draft = all MASK.
Training:  equal data and steps to the AR model. Drafts = noised references and (after warm-up) the model's own drafts.
           Target arms:
             fixed     = the reference program (expected to collapse: many programs fit the same examples)
             proximal  = the correct program nearest (slot Hamming) to the draft, found by a bounded enumerative search
                         from the draft over programs behaviourally equal to the reference on 64 random probe inputs;
                         fallback = reference. (Daimi, arXiv 2611.22737.)
Arms:      R1 refiner-fixed + checker; R2 refiner-proximal, no checker features; R3 refiner-proximal + checker features;
           R4 (only if R3 passes L1) R3 with NCM-style coarse-to-fine levels (op family first, then op).
           Every refiner arm stops as soon as the visible checker passes, up to K = 16 passes.
Metrics:   hidden-test solve rate vs passes K in {1, 2, 4, 8, 16}; wall-clock ms per task at batch 1 with CUDA graphs
           for BOTH the refiner and the AR + repair baseline (re-timed the same way); false-accept rate (visible pass,
           hidden fail).
Lines:     L1 R3 >= 72.0% hidden solve (within ~2 points of AR + repair) at <= 1/3 of AR + repair's median wall-clock.
           L2 proximal works: R2 >= R1 + 10 points.   L3 checker features help: R3 >= R2 + 3 points.
           L4 levels help (R4 only): R4 >= R3 + 3 points at equal or lower wall-clock.
Prediction: R1 < 45% (target averaging); R2 60-70%; R3 65-75% within 2-4 passes; L1 passes on speed (one 6-slot pass
           vs ~16 x 6 sequential token passes) but is a coin flip on accuracy; L4 fails (a 6-slot grid is too short for
           levels to matter). False accepts similar to AR's (~20% of accepted at high N).
Next if L1 passes: 08b measure DSL coverage on real tasks (what share of MBPP/HumanEval a richer DSL can express), then
           the Buffalo hybrid (giant writes the skeleton, refiner fills slots), scored by the LADDER's time to a verified
           answer and its quality rule.

## (pre-registered)  side: MoE->dense family, Phase 0 (Wick's idea; spec written with Gemini, 2026-11-22)
Idea:      distill one big MoE into small dense specialists (code / math / prose), each the size of the MoE's active
           parameters, calibrated and distilled on its own domain. Reference: Kim et al., "Pruning and Distilling
           Mixture-of-Experts into Dense Language Models", arXiv 2605.28207 (NeurIPS 2026 oral; verified): the dense FFN
           is a concatenation of k selected experts per layer, then distillation. Prior art to check before claiming
           novelty: task-specific MoE pruning (Chen et al. 2022) and "Less is MoE: Trimming Experts in Domain-Specialist
           Language Models" (2026).
Pilot seen (7 prompts, layer 13 only, prefill mass): within-domain top-8 sets share 4-6 experts, across domains 0.
Pilot 2 (same 7 prompts, all 36 layers, prefill ~300-430 words each; Wick/Gemini script; NOT the verdict: 2 per domain):
           routing-mass cosine within domain 0.79 (code) / 0.91 (math) / 0.86 (prose) vs across 0.04-0.15, in EVERY band
           (early, middle, late), not just the middle. J@8 across domains ~0.00-0.03 vs within 0.46-0.68.
           Mass held by the domain's top-4 experts/layer: code 28.5%, math 35.7%, prose 41.6%; top-16: 65-77%.
           "math_plain" (math in words) vs notation-heavy math: cosine 0.46, vs prose 0.20: routing follows FORM
           (notation, code tokens) at least as much as topic, so a specialist calibrated on one form of a domain may not
           cover the other (the spec's hybrid-task cliff, seen at Phase 0). Layer 35 rows are a trace artifact (1 step).
Pilot 3 (one C++ sample: first 120 lines of Buffalo's session.cpp, newlines flattened by tr, so form is doubly odd):
           cosine vs the two typed-Python prompts 0.42 / 0.53, vs math 0.13, vs prose 0.17 (mid layers similar).
           Reading: a shared "code" region exists across languages (3-4x closer to code than to math/prose), but
           language/form splits it roughly in half, the same size of split as math_plain vs notation math (0.46).
           So a specialist needs calibration data spanning languages and forms. Caveats: one sample, header-heavy,
           newlines removed; the planned run keeps newlines and uses function bodies.
Known biases in pilots 1-3 (fix before the verdict run): same-form prompt pairs inflate within-domain similarity;
           the gpt-oss chat template (identical system block) is counted after step 8 and inflates every similarity;
           within pairs are single-vs-single but cross pairs merged-vs-merged; layer 35 has 1 step and must be dropped.
Verdict-run protocol (fixed 2026-11-22, before tracing): experiments/speed/phase0_family.py. 36 prompts from public
           data, 12 per domain, each domain spread over forms (code: python/js/cpp/java/go/rust from HumanEvalPack; math:
           GSM8K words, MATH LaTeX; prose: Wikipedia, CNN/DailyMail, TinyStories), >= 250 words each. Template positions
           (measured from a 1-character prompt) and the last 8 positions excluded; last layer dropped; single-vs-single.
           "within" in the GO line = mean over ANY two prompts of the same domain (within-form and cross-form averaged);
           within-form and cross-form also reported separately. Run only when no benchmark is running.
Phase 0:   gpt-oss-120b route traces, PREFILL only (steps >= 8), >= 10 prompts per domain of >= 200 tokens each,
           public sources (code: HumanEval/MBPP-style functions; math: GSM8K/MATH problems with worked solutions;
           prose: encyclopedia or news paragraphs). Tool: experiments/speed/domain_overlap.py.
Metrics:   per layer: within- vs across-domain routing-mass overlap; cov_dom vs cov_gen = share of a held-out prompt's
           routing mass covered by the top-k (k = 4, what an active-size dense student keeps) experts picked from its
           own domain's other prompts vs from all other prompts. gain = cov_dom - cov_gen prices the structural value
           of domain calibration (the spec's Phase 1 ablation) for free. Report early / middle / late thirds.
Lines:     GO if in the middle third: across <= within - 0.20 AND gain >= +0.10.
           NO-GO for domain calibration if gain < +0.05 in both middle and late thirds (then any specialist benefit would
           come from distillation alone, which the spec's ablation arm would then test).
Prediction: GO in the middle layers (gain +0.10 to +0.20), weaker early and late; but cov_dom at k = 4 only ~0.3-0.45,
           so even a domain-calibrated 4-expert student starts with less than half the routing mass: distillation
           carries most of the recovery either way.
Note on scale (amends my 2026-11-22 toy-MoE suggestion): Gemini's spec is right that a toy MoE trained from scratch
           may route by syntax, not domain. A small REAL pretrained MoE (OLMoE-1B-7B, open data, ~4 GB at 4 bits) could
           make Phase 1 runnable on the 3080 without the cloud; to be sized after Phase 0.
