# 02 — Search and refinement (claim C4)

Do many cheap decisions substitute for parameters? A small (~4.8M) and a large (~25M, 5x) Sudoku
solver are trained identically; at test time each spends extra forward passes three ways:

- **sample + vote**: N sampled solves, answer = most common grid (no checker)
- **sample + check**: N sampled solves, answer = any grid that passes the rules and keeps the clues
  (the checker never sees the solution)
- **repair**: one solve, then blank rule-breaking + least-confident cells and refill, up to 20 rounds

Compute is counted in small-model forward passes (a large pass = 5 small). The eval prints the best
accuracy each model reaches at <= each compute level: the equal-compute comparison.

Grids come from a randomized backtracking generator (train and eval pools use different seeds),
shuffled with the standard Sudoku symmetries. Accuracy = a valid completion of the puzzle.

```bash
python sudoku.py train --size small      # ~10 min on a 3080
python sudoku.py train --size large      # ~30 min
python sudoku.py eval --runs runs/sudoku_small runs/sudoku_large            # 30 clues, 1000 puzzles
python sudoku.py eval --runs runs/sudoku_small runs/sudoku_large --clues 25 # harder
```

CPU smoke test (0.1M model, 4k steps, 50 clues): iterative 95.0%, repair 99.0%, 8 checked samples 99.5%.

Arithmetic is the second domain, after Sudoku.
