# 01 — Plain LM vs unified-menu decider (claims C2 and C3)

Two 5.4M-parameter models, same architecture, same data, same steps:

- **lm**: next-token loss only.
- **menu**: next-token loss + a unified-menu loss. One softmax over the vocabulary
  *and* every prefix (2..8 tokens) of every menu candidate. Target = longest
  candidate prefix matching the true continuation, else the next token.
  The vocabulary head is shared, so the menu model is still a full LM.

Menus come from a **store** (5M tokens of TinyStories held apart from training,
suffix-array indexed) and from **earlier in the same story**. They never include
the training document's future.

## Run (on the 3080)

```bash
pip install -r ../../requirements.txt
python prep.py --download                     # ~300 MB of TinyStories V2, a few minutes on CPU
python train.py --mode lm   --name lm5m       # ~5.4M params, 20k steps
python train.py --mode menu --name menu5m --isolate --accept 0.5,0.7,0.9
# optional: judge perplexity of generated stories under a bigger reference model
python train.py --mode menu --name menu5m --judge roneneldan/TinyStories-33M
```

Outputs: `runs/<name>/results.json`, `samples.txt`, `model.pt`.

## What gets measured

| Metric | Meaning | Claim |
|---|---|---|
| `val_lm_loss` | next-token loss, vocabulary only | C3: does the menu loss damage the LM? |
| `tokens_per_step` | teacher-forced walk on held-out stories | C2: tokens per decision |
| `errors_per_1k_tokens` | wrong picks per 1,000 tokens | C2/C3: speed vs. accuracy |
| `oracle_tokens_per_step_same_menus` | perfect decider on the same menus | ceiling for `tokens_per_step` |
| `gen_tokens_per_step`, `gen_distinct2`, `gen_repeated_4gram_share` | free generation | C3: does it copy lazily / loop? |
| `judge_ppl` | perplexity of generated stories under `--judge` | C3: text quality |

**Decision rule in the walk (`--accept`, default 0.5):** the model's probabilities
are pooled per prefix across all options that start with it (so "Once upon a"
shared by 8 candidates isn't split 8 ways), and the longest prefix with total
probability ≥ 0.5 is accepted. Lower = more tokens per step, more errors.

## Smoke test (Claude's workspace, CPU, toy templated stories, 0.1M params, 1.5k steps)

| | val loss | tokens/step | errors / 1k tokens | oracle tok/step |
|---|---|---|---|---|
| lm | 0.272 | 1.00 | 110 | — |
| menu | 0.385 | 2.71 | 150 | 5.86 |

Pipeline works end to end. Numbers are not evidence of anything at this size.

## Run 1 lesson: isolate the option head

Without `--isolate`, the menu loss fights the LM loss on shared weights (it treats
the correct next token as a negative wherever a longer option matches, and its
gradients reach the tied embeddings and the trunk). On TinyStories that cost +31%
val loss. `--isolate` lets the option head read the LM's features without changing
them, so the LM trains exactly as in lm mode.

## Known limitations

- Candidates are encoded as a position-weighted mean of token embeddings (cheap,
  FPGA-friendly "precomputed vector"), not by reading them with the model.
  If C2 fails, try a richer candidate encoder before concluding.
- The model is a small transformer for convenience. The FPGA target is a
  state-space model; the menu mechanism doesn't depend on the backbone.
- Walk and generation run one forward pass per step (no KV cache): fine for
  evaluation, not a speed measurement.
