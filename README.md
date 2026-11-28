# Decisions

> **Current work (since 2026-11-21): the speed wall in Buffalo.** Start with [SPEED_WALL.md](SPEED_WALL.md):
> status, best configs, what was learned, what is in progress, and the queue. The original decision-model / FPGA
> research below is shelved; its results stay in LOG.md.

Can a tiny decision model, picking from runtime menus instead of a fixed
vocabulary, produce LLM-like output — and does running it on an FPGA turn
decisions per second into capability?

## Thesis

An LLM step is a decision over a fixed menu: the vocabulary, one token per
option. A decision model's menu arrives at runtime and its options can be any
length (a token, a phrase, a sentence, a function). The LLM is the special case.

The system here is:

- **Store**: a corpus plus an index. Language and facts live here, not in the weights.
- **Proposer**: cheap, non-neural. Returns candidate continuations from the store
  and from earlier in the current document.
- **Decider**: a small model (target ~5M parameters, ternary) that scores one
  **unified menu** — the full token vocabulary plus every candidate and its
  prefixes — in a single pass. Picking a token is the built-in fallback, so a
  miss costs nothing extra.
- **Hardware (later)**: the decider on an FPGA with weights in on-chip RAM.
  On-chip, reading a token costs about the same as generating one, so the store
  mainly buys *quality*; the FPGA's decisions per second buy *search and refinement*.

## Claims that must hold for any configuration

Every knob (model, training, harness, FPGA) is adjustable, so the project could
iterate forever. These three claims sit upstream of every knob; if one fails,
no tuning rescues it.

| # | Claim | Measured by | Fails if |
|---|---|---|---|
| C1 | The store contains good candidates | `00_menu_oracle` | realistic tok/dec < 1 on the target domain |
| C2 | A small model can recognize them | `01_unified_menu`, teacher-forced decider eval | decider tok/step barely beats 1, or its error rate is high |
| C3 | Store-backed beats plain at equal size | `01_unified_menu`, plain vs menu | menu model's text is worse than the plain LM's |

A fourth, for the FPGA line:

| C4 | Extra test-time decisions buy capability | `02_search`, `03_pbe` | accuracy vs refinement steps flattens early |

## Rules

1. **Fix the metric and commit before running.** Every future experiment follows
   two non-negotiable steps:
   - **(a) Pre-registration commit:** Write the pre-registered entry (fixed
     metrics and pass/fail lines) in `LOG.md`, then commit (and push once a
     private remote is attached) a dedicated `prereg: <exp_name>` commit BEFORE
     launching any training script. Never alter thresholds after seeing results.
   - **(b) Provenance stamping:** Stamp `git_sha` (`git rev-parse HEAD`) and RNG
     seeds into every saved `eval_*_results.json`.
2. **Ceilings are labelled as ceilings.** Oracle numbers and pass@k never get
   compared to real results as if they were real results.
3. **Equal-compute comparisons.** A model that searches gets compared to a
   bigger model searching under the same budget and selection rule.
4. **Nothing sees the answer at selection time.** Majority vote, a verifier
   that doesn't know the answer, or a learned judge.
5. **Budget before reassessing.** Iterate freely inside an experiment, but stop
   and review after the planned number of iterations.
6. **Public benchmarks only.** Kept separate from the reasoning-core / zoo project.

## Experiments

| Dir | Question | Hardware | Status |
|---|---|---|---|
| `00_menu_oracle` | C1: how much could a perfect decider get from a retrieval menu? | CPU, minutes | done |
| `01_unified_menu` | C2 + C3: plain 5M LM vs unified-menu model, TinyStories and code (5-fold CV) | GPU, hours | done; second-repo replication running |
| `02_search` | C4: selection vs refinement vs size on Sudoku and multiplication; GPU latency and branch diversity | GPU | done; latency pending |
| `03_pbe` | C4 on programs: typed list DSL, visible vs hidden test tiers (stage A); verdict lag + learned checker (B); program library as store (C) | GPU | stage A ready |
| `04_granular` | Can ONE model do fine (next-token) and coarse (next-chunk) decisions? Window + prefix length + chunk length sampled; decoy and realistic menus; transfer, interference, floor (1M/5M/20M) | GPU | pre-registered |
| `05_rtl` | Fit + clock + cycle count in free Vivado / Verilator | CPU | planned |

Hardware is bought only after C1–C3 hold and `03_rtl` shows the design fits.

## Prior work to know

- Pointer-generator networks (See et al., 2017): generate from vocab or copy from input.
- CoG, *Copy is All You Need* (Lan et al., 2023): one softmax over tokens and retrieved phrases.
- REST (He et al., 2023): retrieval-based speculative decoding from a suffix-array datastore.
- kNN-LM, infini-gram, RETRO: retrieval-augmented language modelling.
- TRM, *Less is More: Recursive Reasoning with Tiny Networks* (2025): 5–7M models refining answers.
- TerEffic (2025): ternary LLM inference fully on-chip on FPGA.

## Parked ideas (not now; kept so they don't get lost or creep into current runs)

- **Math.** Compare with code and prose. Prediction: low copy ceiling for problem solving, but math
  has exact answers, so it suits the search/refine side (C4) far more than the menu side.
- **Trading.** At FPGA decision rates, wall-clock time almost stops: hundreds of revisions before one
  order. Caveat: more deliberation over the same noisy information doesn't create an edge, and
  exchange latency, not compute, is usually the binding constraint. Paper trading only.
- **More Agents Is All You Need** (2024): sampling-and-voting, accuracy scaling with the number of
  agents. Directly relevant to C4: it's the majority-vote baseline any search must beat (rule 4).
- **Holed frames / skip-grams.** Room measured (gap_oracle: 0.54 anchors/position on CORE, 0.13 on
  TinyStories). Next would be a frame-walk counting decisions saved vs verbatim, or multi-token
  prediction heads on the LM side.
