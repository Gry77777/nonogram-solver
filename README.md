# Nonogram Solver

Entry for make.fun — "Build the best nonogram solver, 2 December 2026".

## How it runs

The grader runs `node /bot/main.ts` once. The program reads every
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`.

`puzzle.txt` format: first line `width height`, then the row clues
(top to bottom), then the column clues (left to right); block lengths
separated by spaces, `0` or an empty line for an empty clue.
`solution.txt`: one line per row, `#` for filled, `.` for empty.

## Method

- Exact line analysis with a forward/backward automaton DP over the
  clue blocks: per-cell forced values plus capped completion counts.
- Constraint propagation across rows and columns to a fixpoint.
- Deterministic depth-first search that branches on the line with the
  fewest completions, enumerating whole-line patterns; a second
  attempt with the opposite pattern order runs if the first exhausts
  its (fixed, deterministic) branch budget.
- No randomness and no wall-clock decisions, so repeated runs on the
  same input are byte-identical.

Only Node.js built-in modules are used; there are no dependencies.

## License

MIT — see `LICENSE`.
