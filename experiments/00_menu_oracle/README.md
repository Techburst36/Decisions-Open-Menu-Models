# 00 — Menu oracle (claim C1)

How good could a decision model + retrieval menu be, if the decider were perfect?

`menu_oracle.py` indexes a corpus with a suffix array, walks held-out text, and
at each step offers K candidate continuations (up to `--span` tokens) from the
store and from earlier in the same document. An oracle picks the candidate with
the longest correct prefix and cuts at the first wrong token. A real decider can
only do worse, so these numbers are a **ceiling**.

CPU only, needs numpy. 5M tokens index in ~25 s.

## Run

```bash
# prose
python menu_oracle.py --train TinyStoriesV2-GPT4-train.txt --max-train-tokens 5000000
# one of your repos
python menu_oracle.py --train ~/some_repo --ext .py
# store-only comparison, fixed cut points, more span
python menu_oracle.py --train ~/some_repo --ext .py --no-self --cuts 1,2,4,8 --span 16
```

Low CPU impact: prefix with `nice -n 19`.

## Reading the output

- `tok/dec`: tokens per decision, misses free. **With a unified menu (tokens always
  on the menu) this is the realistic number** — a miss is just picking a token.
- `tok/dec+miss` and the sensitivity table: a cascade design where a miss costs
  extra decisions.
- `hit%`: the menu contained the right next token. `pad%`: hits that came from the
  frequent-token filler, not a context match. `self%`: hits from earlier in the doc.
- `rank1%`: the top candidate was already best. High = the proposer does the work;
  low = a decider has real choices to make.
- `menu us`: Python time to build one menu (upper bound; a compiled index is far faster).

## Kill condition

C1 fails on a domain if `tok/dec` (miss cost 0) stays near 1 there.
