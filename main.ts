// Nonogram solver v3 for make.fun "Build the best nonogram solver".
// Runs once as: node /bot/main.ts
// Reads every /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
// Same core as v1 (exact line analysis with a forward/backward automaton
// DP, constraint propagation, deterministic whole-line DFS) plus:
//   - per-cell completion marginals (forward x backward DP counts),
//     computed on demand for probing / branching / fallback scoring
//     only, so the propagation hot path costs the same as v1;
//   - root probing (singleton consistency): tentatively set a cell,
//     propagate, fix values that contradict or that both trials
//     agree on. Runs only when propagation leaves a hard grid;
//   - cell branching when the best line has too many completions to
//     enumerate, ordered by marginal counts;
//   - a greedy completion fallback: when the search budget runs out,
//     the best partial grid seen is completed line by line (patterns
//     scored by crossing-line marginals) instead of emitting the raw
//     partial grid.
//   - a global work budget shared by the whole batch (see below), so
//     an adversarial batch of nothing but huge noise puzzles cannot
//     overrun the contest time limit.
// Changes in v3:
//   - probing also runs inside the search, at shallow nodes (depth
//     1..2) of still-hard grids: a branch decision changes what
//     propagation can see, so cells undecidable at the root can become
//     decidable there, and fixing them prunes the whole subtree. It
//     has its own small deterministic trial/node caps and every line
//     analysis it runs is charged to the same work budget as v2;
//   - the fallback completion is followed by a deterministic
//     min-conflicts repair pass (fixed scan order, fixed tie-breaks,
//     capped steps, charged to the work budget under its own small
//     allowance) that flips cells of violated lines to maximize the
//     number of satisfied lines, returning the best grid it saw.
// No randomness, no wall-clock decisions: all budgets are deterministic
// counters (search nodes, probe trials, charged line-analysis work), so
// two runs on the same input produce byte-identical output.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, statSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = "/input";
const OUTPUT_DIR = "/output";
const COUNT_CAP = 100000; // completion counts are capped here; only used for ordering

// ---------- global deterministic work budget ----------
// Every line analysis charges (line length + 1) x (automaton states),
// tripled when marginals are computed (the backward-count DP costs
// about that much extra); every enumerated completion charges its
// length. Charges depend only on the input and the deterministic
// execution path, never on the clock, so the budget cuts in at exactly
// the same point on every run. Calibration on this machine: standard
// 10-puzzle batch ~0.78e9 units / ~19s; an all-noise 68-70 batch
// ~5.2e9 units / ~115s unbounded, i.e. ~40M units per second. The cap
// below bounds even that worst batch to ~1.58e9 units (~40s), well
// under the 60s contest limit, while leaving the standard batch
// (0.78e9) completely untouched.
// The batch cap is shared: before puzzle i of N, the limit is set to
// GLOBAL_WORK_LIMIT - MIN_PER_PUZZLE * (puzzles still to come), so
// every puzzle is guaranteed its minimum share and early puzzles can
// only borrow from the shared pool, never from a later puzzle's share.
class BudgetError extends Error {}
const WORK = { used: 0, limit: Infinity };
function chargeWork(units) {
  WORK.used += units;
  if (WORK.used > WORK.limit) throw new BudgetError();
}
const GLOBAL_WORK_LIMIT = 1500000000;
// Extra units granted once per puzzle when its budget runs out, so the
// fallback completion (greedy/majority) can still run; if even that is
// exhausted the solver degrades to a trivial fill (see Solver.solve).
const FALLBACK_WORK_ALLOWANCE = 8000000;
// Extra units granted once per puzzle for the min-conflicts repair of
// the fallback completion; sized to cover REPAIR_STEP_CAP steps of
// candidate evaluations even on a 70x70 grid.
const REPAIR_WORK_ALLOWANCE = 16000000;
// In-search probing caps (deterministic counters, per attempt).
const SEARCH_PROBE_MAX_DEPTH = 2;
const SEARCH_PROBE_NODE_CAP = 6;
const SEARCH_PROBE_TRIALS = 64;
const SEARCH_PROBE_CELLCAP = 10;
const SEARCH_PROBE_MAXPASSES = 3;
// Local-search repair caps (deterministic counters, per puzzle).
const SHIFT_STEP_CAP = 250;
const REPAIR_STEP_CAP = 800;
const REPAIR_PLATEAU_CAP = 300;

// ---------- parsing ----------

// puzzle.txt layout (as specified by the bounty):
//   line 1: width height
//   next H lines: row clues, top to bottom; block lengths separated by spaces
//   next W lines: column clues, left to right
// A clue of "0" or an empty line means no filled cells in that line.
function parsePuzzle(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim());
  while (lines.length && lines[lines.length - 1] === "") lines.pop();
  if (lines.length === 0) return null;

  let W, H, idx;
  const first = lines[0].split(/\s+/).filter(Boolean).map(Number);
  if (first.length >= 2) {
    W = first[0]; H = first[1]; idx = 1;
  } else if (first.length === 1 && lines.length > 1) {
    W = first[0];
    H = Number(lines[1].split(/\s+/).filter(Boolean)[0]);
    idx = 2;
  } else {
    return null;
  }
  if (!Number.isFinite(W) || !Number.isFinite(H) || W <= 0 || H <= 0) return null;

  const parseClue = (s) => {
    if (s === undefined || s === "") return [];
    return s.split(/\s+/).filter(Boolean).map(Number).filter((x) => Number.isFinite(x) && x > 0);
  };
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[idx + r]));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[idx + H + c]));
  return { W, H, rowClues, colClues };
}

// ---------- line analysis ----------
// Automaton over states (k, r): k blocks completed, current filled run
// length r (0 = in a gap). The state list and structural transitions
// depend only on the clue list, so they are built once per clue list
// and cached. Forward/backward reachability then gives, per cell,
// whether it can be filled / can be empty, plus the (capped) number of
// completions. With marginals=true it also returns fillCount[i]: the
// (capped) number of completions in which cell i is filled.
// Returns null on contradiction.
const automatonCache = new Map();
function buildAutomaton(clues) {
  let auto = automatonCache.get(clues);
  if (auto) return auto;
  const m = clues.length;
  const states = []; // {k, r}
  const index = new Map();
  const addState = (k, r) => {
    const key = k * 1024 + r;
    if (!index.has(key)) { index.set(key, states.length); states.push({ k, r }); }
    return index.get(key);
  };
  for (let k = 0; k <= m; k++) {
    const maxR = k < m ? clues[k] : 0;
    for (let r = 0; r <= maxR; r++) addState(k, r);
  }
  const accepting = states.map(({ k, r }) =>
    (k === m && r === 0) || (m > 0 && k === m - 1 && r === clues[m - 1]));
  // Structural transitions per state: fill -> state idx or -1, empty -> idx or -1.
  const trans = states.map(({ k, r }) => {
    let fill = -1, empty = -1;
    if (k < m && r < clues[k]) fill = addState(k, r + 1);
    if (r === 0) empty = addState(k, 0);
    else if (k < m && r === clues[k]) empty = addState(k + 1, 0);
    return { fill, empty };
  });
  auto = { states, trans, accepting, start: index.get(0) };
  automatonCache.set(clues, auto);
  return auto;
}

function analyzeLine(cells, clues, marginals = false) {
  const n = cells.length;
  const auto = buildAutomaton(clues);
  const S = auto.states.length;
  chargeWork((n + 1) * S * (marginals ? 3 : 1));
  const F = new Uint8Array((n + 1) * S);
  const cnt = new Float64Array((n + 1) * S);
  F[auto.start] = 1;
  cnt[auto.start] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S, next = (i + 1) * S;
    const cell = cells[i];
    for (let s = 0; s < S; s++) {
      if (!F[base + s]) continue;
      const ways = cnt[base + s];
      const { fill, empty } = auto.trans[s];
      if (cell !== 1 && empty >= 0) { F[next + empty] = 1; cnt[next + empty] = Math.min(COUNT_CAP, cnt[next + empty] + ways); }
      if (cell !== -1 && fill >= 0) { F[next + fill] = 1; cnt[next + fill] = Math.min(COUNT_CAP, cnt[next + fill] + ways); }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (auto.accepting[s]) total = Math.min(COUNT_CAP, total + cnt[n * S + s]);
  if (total === 0) return null;

  const B = new Uint8Array((n + 1) * S);
  for (let s = 0; s < S; s++) if (auto.accepting[s]) B[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, next = (i + 1) * S;
    const cell = cells[i];
    for (let s = 0; s < S; s++) {
      const { fill, empty } = auto.trans[s];
      let ok = false;
      if (cell !== 1 && empty >= 0 && B[next + empty]) ok = true;
      if (!ok && cell !== -1 && fill >= 0 && B[next + fill]) ok = true;
      if (ok) B[base + s] = 1;
    }
  }

  // Backward completion counts, only when marginals are requested:
  // bcnt[i][s] = number of ways to complete the line from position i
  // in state s (respecting fixed cells).
  let fillCount = null;
  if (marginals) {
    const bcnt = new Float64Array((n + 1) * S);
    for (let s = 0; s < S; s++) if (auto.accepting[s]) bcnt[n * S + s] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const base = i * S, next = (i + 1) * S;
      const cell = cells[i];
      for (let s = 0; s < S; s++) {
        const { fill, empty } = auto.trans[s];
        let t = 0;
        if (cell !== 1 && empty >= 0) t += bcnt[next + empty];
        if (cell !== -1 && fill >= 0) t += bcnt[next + fill];
        bcnt[base + s] = Math.min(COUNT_CAP, t);
      }
    }
    fillCount = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const base = i * S, next = (i + 1) * S;
      const cell = cells[i];
      if (cell === -1) continue;
      for (let s = 0; s < S; s++) {
        if (!F[base + s]) continue;
        const { fill } = auto.trans[s];
        if (fill >= 0 && B[next + fill]) {
          fillCount[i] = Math.min(COUNT_CAP, fillCount[i] + cnt[base + s] * bcnt[next + fill]);
        }
      }
    }
  }

  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const base = i * S, next = (i + 1) * S;
    const cell = cells[i];
    for (let s = 0; s < S; s++) {
      if (!F[base + s]) continue;
      const { fill, empty } = auto.trans[s];
      if (cell !== -1 && fill >= 0 && B[next + fill]) canFill[i] = 1;
      if (cell !== 1 && empty >= 0 && B[next + empty]) canEmpty[i] = 1;
    }
    if (!canFill[i] && !canEmpty[i]) return null;
    if (cell === 1 && !canFill[i]) return null;
    if (cell === -1 && !canEmpty[i]) return null;
  }
  return { canFill, canEmpty, count: total, fillCount, B, auto };
}

// Enumerate up to `limit` completions of a line, in a fixed order
// (at each cell, the filled branch is walked before the empty branch,
// unless order is 1).
function enumerateLine(cells, clues, analysis, limit, order = 0) {
  const n = cells.length;
  const { B, auto } = analysis;
  const S = auto.states.length;
  const out = [];
  const pattern = new Int8Array(n);
  const walk = (i, s) => {
    if (out.length >= limit) return;
    if (i === n) {
      if (auto.accepting[s]) { out.push(Int8Array.from(pattern)); chargeWork(n); }
      return;
    }
    const cell = cells[i];
    const next = (i + 1) * S;
    const { fill, empty } = auto.trans[s];
    const tryFill = () => {
      if (cell !== -1 && fill >= 0 && B[next + fill]) {
        pattern[i] = 1;
        walk(i + 1, fill);
      }
    };
    const tryEmpty = () => {
      if (cell !== 1 && empty >= 0 && B[next + empty]) {
        pattern[i] = -1;
        walk(i + 1, empty);
      }
    };
    if (order === 0) { tryFill(); if (out.length < limit) tryEmpty(); }
    else { tryEmpty(); if (out.length < limit) tryFill(); }
  };
  walk(0, auto.start);
  return out;
}

// ---------- solver ----------

class Solver {
  constructor(W, H, rowClues, colClues, nodeBudget, probeBudget) {
    this.W = W; this.H = H;
    this.rowClues = rowClues; this.colClues = colClues;
    this.nodeBudget = nodeBudget;   // search nodes per attempt
    this.probeBudget = probeBudget; // probe trial propagations per attempt
    this.nodes = 0;
    this.order = 0;
    this.searchProbeState = { left: 0 };
    this.searchProbeNodes = 0;
    this.bestPartial = null;
    this.bestUnknown = Infinity;
  }

  lineCells(grid, line, scratch) {
    const { W, H } = this;
    if (line < H) {
      for (let c = 0; c < W; c++) scratch[c] = grid[line * W + c];
      return W;
    }
    const col = line - H;
    for (let r = 0; r < H; r++) scratch[r] = grid[r * W + col];
    return H;
  }

  setLineCell(grid, line, j, v) {
    const { W, H } = this;
    if (line < H) grid[line * W + j] = v;
    else grid[j * W + (line - H)] = v;
  }

  cellIndex(line, j) {
    const { W, H } = this;
    return line < H ? line * W + j : j * W + (line - H);
  }

  // The two lines through the cell at (line, j).
  cellLines(line, j) {
    const { H } = this;
    return line < H ? [line, H + j] : [j, line];
  }

  cluesFor(line) {
    return line < this.H ? this.rowClues[line] : this.colClues[line - this.H];
  }

  // Propagate starting from the given seed lines, writing per-line
  // analyses into `info`. Returns the number of newly set cells,
  // or -1 on contradiction.
  propagate(grid, seeds, info) {
    const { W, H } = this;
    const inQueue = new Uint8Array(H + W);
    const queue = [];
    for (const s of seeds) if (!inQueue[s]) { queue.push(s); inQueue[s] = 1; }
    const scratch = new Int8Array(Math.max(W, H));
    let head = 0, setCount = 0;
    while (head < queue.length) {
      const line = queue[head++];
      inQueue[line] = 0;
      const len = this.lineCells(grid, line, scratch);
      const res = analyzeLine(scratch.subarray(0, len), this.cluesFor(line));
      if (!res) return -1;
      info[line] = res;
      for (let j = 0; j < len; j++) {
        if (scratch[j] !== 0) continue;
        let v = 0;
        if (res.canFill[j] && !res.canEmpty[j]) v = 1;
        else if (res.canEmpty[j] && !res.canFill[j]) v = -1;
        if (v !== 0) {
          this.setLineCell(grid, line, j, v);
          setCount++;
          const cross = line < H ? H + j : j;
          if (!inQueue[cross]) { queue.push(cross); inQueue[cross] = 1; }
        }
      }
    }
    return setCount;
  }

  allLines() {
    const out = [];
    for (let i = 0; i < this.H + this.W; i++) out.push(i);
    return out;
  }

  // Find the not-fully-determined line with the fewest completions
  // (>= 2), using the analyses cached at the propagation fixpoint.
  pickLine(grid, info) {
    const { W, H } = this;
    const scratch = new Int8Array(Math.max(W, H));
    let bestLine = -1, bestCount = Infinity;
    for (let line = 0; line < H + W; line++) {
      const len = this.lineCells(grid, line, scratch);
      let unknowns = 0;
      for (let j = 0; j < len; j++) if (scratch[j] === 0) unknowns++;
      if (unknowns === 0) continue;
      const res = info[line];
      if (!res) return { contradiction: true };
      if (res.count >= 2 && res.count < bestCount) {
        bestCount = res.count; bestLine = line;
        if (bestCount === 2) break;
      }
    }
    if (bestLine < 0) return { done: true };
    const len = bestLine < H ? W : H;
    const cells = new Int8Array(len);
    this.lineCells(grid, bestLine, cells);
    return {
      line: bestLine, cells, analysis: info[bestLine], count: bestCount,
      clues: this.cluesFor(bestLine),
    };
  }

  trackPartial(grid) {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) u++;
    if (u < this.bestUnknown) {
      this.bestUnknown = u;
      this.bestPartial = Int8Array.from(grid);
    }
    return u;
  }

  // One probing pass over the most informative unknown cells (largest
  // minority-completion count). Returns 'contradiction', 'progress'
  // (something was fixed; caller should re-run), or 'stable'.
  probePass(grid, info, cellCap, state) {
    const { W, H } = this;
    const scratch = new Int8Array(Math.max(W, H));
    const cand = [];
    for (let line = 0; line < H + W; line++) {
      const len = this.lineCells(grid, line, scratch);
      const res = analyzeLine(scratch.subarray(0, len), this.cluesFor(line), true);
      if (!res) return "contradiction";
      if (res.count < 2) continue;
      for (let j = 0; j < len; j++) {
        if (scratch[j] !== 0) continue;
        const fc = res.fillCount[j];
        const skew = Math.min(fc, res.count - fc);
        if (skew > 0) cand.push({ line, j, skew, fc, count: res.count });
      }
    }
    cand.sort((a, b) => (b.skew - a.skew) || (a.line - b.line) || (a.j - b.j));
    const nProbe = Math.min(cand.length, cellCap);
    for (let ci = 0; ci < nProbe; ci++) {
      if (state.left <= 0) break;
      const { line, j, fc, count } = cand[ci];
      const idx = this.cellIndex(line, j);
      if (grid[idx] !== 0) continue;
      const firstVal = fc * 2 >= count ? 1 : -1;
      const vals = this.order === 0 ? [firstVal, -firstVal] : [-firstVal, firstVal];
      const seeds = this.cellLines(line, j);
      let contraVal = 0;
      const trials = [];
      for (const v of vals) {
        if (state.left <= 0) break;
        state.left--;
        const t = Int8Array.from(grid);
        t[idx] = v;
        const tinfo = new Array(W + H).fill(null);
        const ok = this.propagate(t, seeds, tinfo) >= 0;
        trials.push({ v, ok, grid: t });
        if (!ok) { contraVal = v; break; }
      }
      if (contraVal !== 0) {
        grid[idx] = -contraVal;
        if (this.propagate(grid, seeds, info) < 0) return "contradiction";
        return "progress";
      }
      if (trials.length === 2 && trials[0].ok && trials[1].ok) {
        // Cells both trials agree on can be fixed in the real grid.
        const t0 = trials[0].grid, t1 = trials[1].grid;
        const fixSeeds = new Set();
        let fixed = 0;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === 0 && t0[i] !== 0 && t0[i] === t1[i]) {
            grid[i] = t0[i];
            fixed++;
            fixSeeds.add((i / W) | 0);
            fixSeeds.add(H + (i % W));
          }
        }
        if (fixed > 0) {
          if (this.propagate(grid, [...fixSeeds], info) < 0) return "contradiction";
          return "progress";
        }
      }
    }
    return "stable";
  }

  probeLoop(grid, info, cellCap, state, maxPasses = Infinity) {
    let passes = 0;
    while (state.left > 0 && passes < maxPasses) {
      const r = this.probePass(grid, info, cellCap, state);
      if (r === "contradiction") return false;
      if (r === "stable") return true;
      passes++;
    }
    return true;
  }

  search(grid, info, depth) {
    this.trackPartial(grid);
    // In-search probing: at shallow nodes of a still-hard grid, spend
    // a few probe trials before branching. The root was already probed
    // in solve(), but a branch decision changes the landscape, so
    // cells that were undecidable there can become decidable here;
    // fixing them prunes the whole subtree below this node.
    if (
      depth >= 1 && depth <= SEARCH_PROBE_MAX_DEPTH &&
      this.searchProbeNodes < SEARCH_PROBE_NODE_CAP &&
      this.searchProbeState.left > 0
    ) {
      let unknowns = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unknowns++;
      if (unknowns * 20 > grid.length * 3) {
        this.searchProbeNodes++;
        if (!this.probeLoop(grid, info, SEARCH_PROBE_CELLCAP, this.searchProbeState, SEARCH_PROBE_MAXPASSES)) return null;
        this.trackPartial(grid);
      }
    }
    const pick = this.pickLine(grid, info);
    if (pick.contradiction) return null;
    if (pick.done) return grid;
    if (this.nodes >= this.nodeBudget) return null;
    const { W, H } = this;
    if (pick.count <= 256 || depth >= 250) {
      const patterns = enumerateLine(pick.cells, pick.clues, pick.analysis, 256, this.order);
      const seeds = [];
      if (pick.line < H) { for (let c = 0; c < W; c++) seeds.push(H + c); }
      else { for (let r = 0; r < H; r++) seeds.push(r); }
      for (const pat of patterns) {
        if (this.nodes >= this.nodeBudget) return null;
        this.nodes++;
        const copy = Int8Array.from(grid);
        const cinfo = info.slice();
        for (let j = 0; j < pat.length; j++) this.setLineCell(copy, pick.line, j, pat[j]);
        if (this.propagate(copy, seeds, cinfo) >= 0) {
          const out = this.search(copy, cinfo, depth + 1);
          if (out) return out;
        }
      }
      return null;
    }
    // Too many completions to enumerate: branch on the single most
    // balanced unknown cell of the line, majority value first.
    const marg = analyzeLine(pick.cells, pick.clues, true);
    if (!marg) return null;
    let bestJ = -1, bestSkew = -1;
    for (let j = 0; j < pick.cells.length; j++) {
      if (pick.cells[j] !== 0) continue;
      const fc = marg.fillCount[j];
      const sk = Math.min(fc, marg.count - fc);
      if (sk > bestSkew) { bestSkew = sk; bestJ = j; }
    }
    const idx = this.cellIndex(pick.line, bestJ);
    const fc = marg.fillCount[bestJ];
    const firstVal = fc * 2 >= marg.count ? 1 : -1;
    const vals = this.order === 0 ? [firstVal, -firstVal] : [-firstVal, firstVal];
    const seeds = this.cellLines(pick.line, bestJ);
    for (const v of vals) {
      if (this.nodes >= this.nodeBudget) return null;
      this.nodes++;
      const copy = Int8Array.from(grid);
      const cinfo = info.slice();
      copy[idx] = v;
      if (this.propagate(copy, seeds, cinfo) >= 0) {
        const out = this.search(copy, cinfo, depth + 1);
        if (out) return out;
      }
    }
    return null;
  }

  // ---------- fallback completion ----------

  cluesOfLine(grid, line) {
    const { W, H } = this;
    const len = line < H ? W : H;
    const out = [];
    let run = 0;
    for (let j = 0; j < len; j++) {
      const v = grid[this.cellIndex(line, j)];
      if (v === 1) run++;
      else { if (run) out.push(run); run = 0; }
    }
    if (run) out.push(run);
    return out;
  }

  satisfiedLines(grid) {
    const { W, H } = this;
    let sat = 0;
    for (let line = 0; line < H + W; line++) {
      const want = this.cluesFor(line);
      const got = this.cluesOfLine(grid, line);
      if (got.length === want.length && got.every((x, i) => x === want[i])) sat++;
    }
    return sat;
  }

  // Complete a partial grid by majority vote of the row marginals.
  majorityComplete(partial) {
    const { W, H } = this;
    const g = Int8Array.from(partial);
    const scratch = new Int8Array(Math.max(W, H));
    for (let r = 0; r < H; r++) {
      const len = this.lineCells(g, r, scratch);
      const res = analyzeLine(scratch.subarray(0, len), this.rowClues[r], true);
      for (let c = 0; c < W; c++) {
        if (g[r * W + c] !== 0) continue;
        g[r * W + c] = res && res.fillCount[c] * 2 > res.count ? 1 : -1;
      }
    }
    return g;
  }

  // Complete a partial grid greedily, in a few passes: lines are taken
  // in ascending completion-count order; each line's pattern is chosen
  // to best agree with the crossing lines' marginals (computed once
  // from the partial grid). A line left with no consistent pattern (an
  // earlier greedy fix damaged it) is repaired with the pattern that
  // disagrees least with its fixed cells.
  greedyComplete(partial) {
    const { W, H } = this;
    const g = Int8Array.from(partial);
    const scratch = new Int8Array(Math.max(W, H));
    // Marginals of the partial grid, used as scoring ratios.
    const baseInfo = new Array(H + W).fill(null);
    for (let line = 0; line < H + W; line++) {
      const len = this.lineCells(partial, line, scratch);
      baseInfo[line] = analyzeLine(scratch.subarray(0, len), this.cluesFor(line), true);
    }
    const ratio = (crossLine, pos) => {
      const ci = baseInfo[crossLine];
      if (!ci || !ci.fillCount || ci.count <= 0) return 0.5;
      return ci.fillCount[pos] / ci.count;
    };
    for (let pass = 0; pass < 3; pass++) {
      let unknowns = 0;
      for (let i = 0; i < g.length; i++) if (g[i] === 0) unknowns++;
      if (unknowns === 0) break;
      // Order lines by fresh completion count.
      const order = [];
      for (let line = 0; line < H + W; line++) {
        const len = this.lineCells(g, line, scratch);
        let u = 0;
        for (let j = 0; j < len; j++) if (scratch[j] === 0) u++;
        if (u === 0) continue;
        const res = analyzeLine(scratch.subarray(0, len), this.cluesFor(line));
        order.push({ line, count: res ? res.count : 0 });
      }
      order.sort((a, b) => (a.count - b.count) || (a.line - b.line));
      for (const { line } of order) {
        const len = line < H ? W : H;
        const clues = this.cluesFor(line);
        const cells = new Int8Array(len);
        this.lineCells(g, line, cells);
        let hasUnknown = false;
        for (let j = 0; j < len; j++) if (cells[j] === 0) hasUnknown = true;
        if (!hasUnknown) continue;
        const res = analyzeLine(cells, clues);
        if (!res) {
          // Repair: least-disagreement pattern of the unconstrained line.
          const zeros = new Int8Array(len);
          const free = analyzeLine(zeros, clues);
          const pats = enumerateLine(zeros, clues, free, 512, 0);
          let bestPat = null, bestDiff = Infinity;
          for (const p of pats) {
            let diff = 0;
            for (let j = 0; j < len; j++) {
              if (cells[j] !== 0 && cells[j] !== p[j]) diff++;
            }
            if (diff < bestDiff) { bestDiff = diff; bestPat = p; }
          }
          if (bestPat) for (let j = 0; j < len; j++) this.setLineCell(g, line, j, bestPat[j]);
          continue;
        }
        const pats = enumerateLine(cells, clues, res, 256, 0);
        let bestPat = null, bestScore = -Infinity;
        for (const p of pats) {
          let score = 0;
          for (let j = 0; j < len; j++) {
            const cross = line < H ? H + j : j;
            const pos = line < H ? line : line - H;
            const r = ratio(cross, pos);
            score += p[j] === 1 ? r : 1 - r;
          }
          if (score > bestScore) { bestScore = score; bestPat = p; }
        }
        if (bestPat) for (let j = 0; j < len; j++) this.setLineCell(g, line, j, bestPat[j]);
      }
    }
    // Any cell still unknown (should not happen): majority vote.
    const rest = this.majorityComplete(g);
    for (let i = 0; i < g.length; i++) if (g[i] === 0) g[i] = rest[i];
    return g;
  }

  // ---------- local-search repair of a completed grid ----------

  // Two deterministic phases, both driven by a run-structure
  // distance per line (0 iff the line is satisfied):
  //   Phase A (run shifts): the greedy fallback typically leaves one
  //     orientation fully satisfied and the other fully violated,
  //     where no single cell flip can improve anything. Shifting a
  //     run of a satisfied line by one cell (one end off, the other
  //     on) keeps that line satisfied while moving a filled cell
  //     between two crossing lines, so it can walk the crossing
  //     lines toward satisfaction without ever breaking its own.
  //   Phase B (min-conflicts flips): take the next violated line in
  //     round-robin order and flip the cell in it that most reduces
  //     the violated-line count (ties: distance, then position).
  //     Visited states are remembered so the walk cannot cycle by
  //     flipping the same cell back and forth.
  // Phase order A -> B -> A. Everything scans in fixed index order,
  // so the whole repair is reproducible. The best grid seen (most
  // satisfied lines) is returned, so repair can never make the
  // fallback worse than its input. Steps are capped by deterministic
  // counters and every candidate evaluation is charged to the global
  // work budget.
  repairComplete(grid) {
    const { W, H } = this;
    const total = W + H;
    const g = Int8Array.from(grid);
    let best = Int8Array.from(g);
    let bestSat = this.satisfiedLines(g);
    if (bestSat === total) return best;
    // Run-structure distance between the line's current runs and its
    // clue: 0 iff the line is satisfied; otherwise the summed run
    // length mismatches plus a penalty per extra/missing run. One
    // pass over the cells, no allocation.
    const lineBad = (line) => {
      const want = this.cluesFor(line);
      const len = line < H ? W : H;
      let bad = 0, wi = 0, run = 0;
      for (let j = 0; j <= len; j++) {
        const v = j < len ? g[this.cellIndex(line, j)] : -1;
        if (v === 1) { run++; continue; }
        if (run > 0) {
          bad += wi < want.length ? Math.abs(run - want[wi]) : run + 4;
          wi++;
          run = 0;
        }
      }
      for (let k = wi; k < want.length; k++) bad += want[k] + 4;
      return bad;
    };
    const bad = new Float64Array(total);
    const viol = new Uint8Array(total);
    let totalViol = 0;
    for (let line = 0; line < total; line++) {
      bad[line] = lineBad(line);
      viol[line] = bad[line] === 0 ? 0 : 1;
      totalViol += viol[line];
    }
    const noteSat = () => {
      const sat = total - totalViol;
      if (sat > bestSat) {
        bestSat = sat;
        best = Int8Array.from(g);
        return true;
      }
      return false;
    };
    const refreshLine = (line) => {
      bad[line] = lineBad(line);
      viol[line] = bad[line] === 0 ? 0 : 1;
    };
    // Crossing lines of the cell at (line, j).
    const crossLines = (line, j) => line < H ? [line, H + j] : [j, line];

    // Phase A: first-improvement run shifts in satisfied lines.
    const phaseShifts = () => {
      let steps = 0;
      let improved = true;
      while (improved && steps < SHIFT_STEP_CAP && totalViol > 0) {
        improved = false;
        scan:
        for (let L = 0; L < total; L++) {
          if (viol[L] !== 0) continue;
          const len = L < H ? W : H;
          // Runs of L as [start, end] pairs.
          const runs = [];
          let s = -1;
          for (let j = 0; j <= len; j++) {
            const v = j < len ? g[this.cellIndex(L, j)] : -1;
            if (v === 1 && s < 0) s = j;
            if (v !== 1 && s >= 0) { runs.push([s, j - 1]); s = -1; }
          }
          for (let ri = 0; ri < runs.length; ri++) {
            const [rs, re] = runs[ri];
            for (const dir of [-1, 1]) {
              // Cells flipped: (offPos -> -1, onPos -> 1) within L.
              const offPos = dir === 1 ? rs : re;
              const onPos = dir === 1 ? re + 1 : rs - 1;
              if (onPos < 0 || onPos >= len) continue;
              if (g[this.cellIndex(L, onPos)] === 1) continue;
              // The gap on the far side must stay >= 1 after the shift.
              if (dir === 1 && ri + 1 < runs.length && runs[ri + 1][0] <= re + 2) continue;
              if (dir === -1 && ri > 0 && runs[ri - 1][1] >= rs - 2) continue;
              chargeWork(W + H);
              const cross1 = L < H ? H + offPos : offPos;
              const cross2 = L < H ? H + onPos : onPos;
              const iOff = this.cellIndex(L, offPos);
              const iOn = this.cellIndex(L, onPos);
              g[iOff] = -1; g[iOn] = 1;
              const b1 = lineBad(cross1), b2 = lineBad(cross2);
              const dViol = (b1 === 0 ? 0 : 1) + (b2 === 0 ? 0 : 1) - (viol[cross1] + viol[cross2]);
              const dBad = b1 + b2 - (bad[cross1] + bad[cross2]);
              if (dViol < 0 || (dViol === 0 && dBad < 0)) {
                bad[cross1] = b1; bad[cross2] = b2;
                viol[cross1] = b1 === 0 ? 0 : 1;
                viol[cross2] = b2 === 0 ? 0 : 1;
                totalViol += dViol;
                steps++;
                improved = true;
                noteSat();
                break scan;
              }
              g[iOff] = 1; g[iOn] = -1;
            }
          }
        }
      }
    };

    // Phase B: min-conflicts single flips with visited-state memory.
    const phaseFlips = () => {
      const visited = new Set();
      const keyOf = () => Buffer.from(g.buffer, g.byteOffset, g.byteLength).toString("latin1");
      visited.add(keyOf());
      let steps = 0, sinceImprove = 0, linePtr = 0;
      while (totalViol > 0 && steps < REPAIR_STEP_CAP && sinceImprove < REPAIR_PLATEAU_CAP) {
        let L = -1;
        for (let k = 0; k < total; k++) {
          const candLine = (linePtr + k) % total;
          if (viol[candLine]) { L = candLine; break; }
        }
        linePtr = L + 1;
        const len = L < H ? W : H;
        const cands = [];
        for (let j = 0; j < len; j++) {
          chargeWork(W + H);
          const idx = this.cellIndex(L, j);
          const [rowLine, colLine] = crossLines(L, j);
          g[idx] = -g[idx];
          const br = lineBad(rowLine), bc = lineBad(colLine);
          g[idx] = -g[idx];
          cands.push({
            j,
            delta: (br === 0 ? 0 : 1) + (bc === 0 ? 0 : 1) - (viol[rowLine] + viol[colLine]),
            badDelta: br + bc - (bad[rowLine] + bad[colLine]),
          });
        }
        cands.sort((a, b) => (a.delta - b.delta) || (a.badDelta - b.badDelta) || (a.j - b.j));
        // Best candidate whose resulting state is unvisited (only
        // the first few are checked; if all of them revisit, restart
        // the memory and take the best move anyway).
        let chosen = null;
        const checkN = Math.min(cands.length, 8);
        for (let ci = 0; ci < checkN; ci++) {
          const idx = this.cellIndex(L, cands[ci].j);
          g[idx] = -g[idx];
          const key = keyOf();
          if (!visited.has(key)) { chosen = { ...cands[ci], key }; break; }
          g[idx] = -g[idx];
        }
        if (!chosen) {
          visited.clear();
          visited.add(keyOf());
          const idx = this.cellIndex(L, cands[0].j);
          g[idx] = -g[idx];
          chosen = { ...cands[0], key: keyOf() };
        }
        visited.add(chosen.key);
        const [rowLine, colLine] = crossLines(L, chosen.j);
        refreshLine(rowLine);
        refreshLine(colLine);
        totalViol += chosen.delta;
        steps++;
        if (!noteSat()) sinceImprove++;
        else sinceImprove = 0;
      }
    };

    try {
      phaseShifts();
      if (totalViol > 0) phaseFlips();
      if (totalViol > 0) phaseShifts();
    } catch (e) {
      if (!(e instanceof BudgetError)) throw e;
      // Work budget exhausted mid-repair: keep the best grid seen.
    }
    return best;
  }

  solve() {
    let globalBest = null, globalBestUnknown = Infinity;
    for (let attempt = 0; attempt < 2; attempt++) {
      this.order = attempt;
      this.nodes = 0;
      this.searchProbeState = { left: SEARCH_PROBE_TRIALS };
      this.searchProbeNodes = 0;
      this.bestPartial = null;
      this.bestUnknown = Infinity;
      const grid = new Int8Array(this.W * this.H);
      const info = new Array(this.W + this.H).fill(null);
      let solved = null;
      try {
        if (this.propagate(grid, this.allLines(), info) < 0) return grid; // contradictory input; emit blanks
        const unknowns = this.trackPartial(grid);
        let probeOk = true;
        // Probing only pays off when propagation leaves a hard grid.
        if (unknowns * 20 > grid.length * 3) {
          probeOk = this.probeLoop(grid, info, 24, { left: this.probeBudget });
          this.trackPartial(grid);
        }
        if (probeOk) solved = this.search(grid, info, 0);
      } catch (e) {
        if (!(e instanceof BudgetError)) throw e;
        // Global work budget exhausted mid-attempt: keep whatever
        // partial grid was tracked and fall through to the fallback.
        this.trackPartial(grid);
      }
      if (solved) return solved;
      if (this.bestPartial && this.bestUnknown < globalBestUnknown) {
        globalBest = this.bestPartial;
        globalBestUnknown = this.bestUnknown;
      }
    }
    // Search budget exhausted: complete the best partial grid seen and
    // keep whichever completion satisfies more line clues. When the
    // global work budget is what ran out, grant a small fixed
    // allowance so the fallback itself can still run; if even that is
    // exhausted, degrade step by step (greedy -> majority -> trivial
    // fill) so a well-formed solution is always produced.
    WORK.limit += FALLBACK_WORK_ALLOWANCE;
    let base = globalBest;
    if (!base) {
      const p = new Int8Array(this.W * this.H);
      try {
        const info = new Array(this.W + this.H).fill(null);
        this.propagate(p, this.allLines(), info);
      } catch (e) {
        if (!(e instanceof BudgetError)) throw e;
      }
      base = p;
    }
    let greedy = null, majority = null;
    try { greedy = this.greedyComplete(base); } catch (e) { if (!(e instanceof BudgetError)) throw e; }
    try { majority = this.majorityComplete(base); } catch (e) { if (!(e instanceof BudgetError)) throw e; }
    let winner = null;
    if (greedy && majority) winner = this.satisfiedLines(greedy) >= this.satisfiedLines(majority) ? greedy : majority;
    else if (greedy) winner = greedy;
    else if (majority) winner = majority;
    if (winner) {
      // Min-conflicts repair runs under its own small allowance on
      // top of the fallback allowance and returns the best grid it
      // saw, so it can only improve on the winner.
      WORK.limit += REPAIR_WORK_ALLOWANCE;
      const repaired = this.repairComplete(winner);
      return this.satisfiedLines(repaired) >= this.satisfiedLines(winner) ? repaired : winner;
    }
    const trivial = Int8Array.from(base);
    for (let i = 0; i < trivial.length; i++) if (trivial[i] === 0) trivial[i] = -1;
    return trivial;
  }
}

// ---------- main ----------

function main() {
  let ids = [];
  try {
    ids = readdirSync(INPUT_DIR).filter((name) => {
      try { return statSync(join(INPUT_DIR, name)).isDirectory(); } catch { return false; }
    }).sort();
  } catch {
    return;
  }
  const minPerPuzzle = Math.floor(GLOBAL_WORK_LIMIT / Math.max(1, ids.length));
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    // This puzzle may spend from the shared pool but must leave every
    // later puzzle its guaranteed minimum share untouched.
    WORK.limit = GLOBAL_WORK_LIMIT - minPerPuzzle * (ids.length - 1 - i);
    let puzzle = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8"));
    } catch { puzzle = null; }
    if (!puzzle) continue;
    const { W, H, rowClues, colClues } = puzzle;
    const solver = new Solver(W, H, rowClues, colClues, 1000, 48);
    let grid;
    try {
      grid = solver.solve();
    } catch (e) {
      if (!(e instanceof BudgetError)) throw e;
      grid = new Int8Array(W * H).fill(-1); // last resort: still emit a well-formed grid
    }
    const lines = [];
    for (let r = 0; r < H; r++) {
      let s = "";
      for (let c = 0; c < W; c++) s += grid[r * W + c] === 1 ? "#" : ".";
      lines.push(s);
    }
    const outDir = join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "solution.txt"), lines.join("\n") + "\n");
  }
}

main();
