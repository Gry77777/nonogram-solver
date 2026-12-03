// Nonogram solver for make.fun "Build the best nonogram solver".
// Runs once as: node /bot/main.ts
// Reads every /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
// Method: exact line analysis with a forward/backward automaton DP
// (forced cells + completion counting/enumeration), constraint
// propagation across rows/columns, then deterministic depth-first
// search that branches on whole lines (fewest completions first).
// No randomness, no wall-clock decisions: two runs on the same input
// produce byte-identical output.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, statSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = "/input";
const OUTPUT_DIR = "/output";
const COUNT_CAP = 100000; // completion counts are capped here; only used for ordering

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
// whether it can be filled / can be empty, plus the (capped) number
// of completions. Returns null on contradiction.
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

function analyzeLine(cells, clues) {
  const n = cells.length;
  const auto = buildAutomaton(clues);
  const S = auto.states.length;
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
  return { canFill, canEmpty, count: total, B, auto };
}

// Enumerate up to `limit` completions of a line, in a fixed order
// (at each cell, the filled branch is walked before the empty branch).
function enumerateLine(cells, clues, analysis, limit, order = 0) {
  const n = cells.length;
  const { B, auto } = analysis;
  const S = auto.states.length;
  const out = [];
  const pattern = new Int8Array(n);
  const walk = (i, s) => {
    if (out.length >= limit) return;
    if (i === n) {
      if (auto.accepting[s]) out.push(Int8Array.from(pattern));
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
  constructor(W, H, rowClues, colClues, branchBudget) {
    this.W = W; this.H = H;
    this.rowClues = rowClues; this.colClues = colClues;
    this.branchBudget = branchBudget;
    this.branches = 0;
    this.lineInfo = new Array(W + H).fill(null);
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

  // Propagate starting from the given seed lines. False on contradiction.
  propagate(grid, seeds) {
    const { W, H } = this;
    const inQueue = new Uint8Array(H + W);
    const queue = [];
    for (const s of seeds) if (!inQueue[s]) { queue.push(s); inQueue[s] = 1; }
    const scratch = new Int8Array(Math.max(W, H));
    let head = 0;
    while (head < queue.length) {
      const line = queue[head++];
      inQueue[line] = 0;
      const len = this.lineCells(grid, line, scratch);
      const clues = line < H ? this.rowClues[line] : this.colClues[line - H];
      const res = analyzeLine(scratch.subarray(0, len), clues);
      if (!res) return false;
      this.lineInfo[line] = res;
      for (let j = 0; j < len; j++) {
        if (scratch[j] !== 0) continue;
        let v = 0;
        if (res.canFill[j] && !res.canEmpty[j]) v = 1;
        else if (res.canEmpty[j] && !res.canFill[j]) v = -1;
        if (v !== 0) {
          this.setLineCell(grid, line, j, v);
          const cross = line < H ? H + j : j;
          if (!inQueue[cross]) { queue.push(cross); inQueue[cross] = 1; }
        }
      }
    }
    return true;
  }

  allLines() {
    const out = [];
    for (let i = 0; i < this.H + this.W; i++) out.push(i);
    return out;
  }

  // Find the not-fully-determined line with the fewest completions
  // (>= 2), using the analyses cached at the propagation fixpoint.
  pickLine(grid) {
    const { W, H } = this;
    const scratch = new Int8Array(Math.max(W, H));
    let bestLine = -1, bestCount = Infinity;
    for (let line = 0; line < H + W; line++) {
      const len = this.lineCells(grid, line, scratch);
      let unknowns = 0;
      for (let j = 0; j < len; j++) if (scratch[j] === 0) unknowns++;
      if (unknowns === 0) continue;
      const res = this.lineInfo[line];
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
    return { line: bestLine, cells, analysis: this.lineInfo[bestLine], clues: bestLine < H ? this.rowClues[bestLine] : this.colClues[bestLine - H] };
  }

  search(grid) {
    const pick = this.pickLine(grid);
    if (pick.contradiction) return null;
    if (pick.done) return grid;
    if (this.branches >= this.branchBudget) return null;
    const patterns = enumerateLine(pick.cells, pick.clues, pick.analysis, 128, this.order || 0);
    for (const pat of patterns) {
      this.branches++;
      const copy = Int8Array.from(grid);
      for (let j = 0; j < pat.length; j++) this.setLineCell(copy, pick.line, j, pat[j]);
      // Propagate from the lines crossing the branched line.
      const seeds = [];
      if (pick.line < this.H) { for (let c = 0; c < this.W; c++) seeds.push(this.H + c); }
      else { for (let r = 0; r < this.H; r++) seeds.push(r); }
      if (this.propagate(copy, seeds)) {
        const out = this.search(copy);
        if (out) return out;
      }
      if (this.branches >= this.branchBudget) return null;
    }
    return null;
  }

  solve() {
    const fullBudget = this.branchBudget;
    for (let attempt = 0; attempt < 2; attempt++) {
      this.order = attempt;
      this.branches = 0;
      this.branchBudget = Math.ceil(fullBudget / 2);
      this.lineInfo = new Array(this.W + this.H).fill(null);
      const grid = new Int8Array(this.W * this.H);
      if (!this.propagate(grid, this.allLines())) return grid; // contradictory input; emit blanks
      const out = this.search(grid);
      if (out) return out;
    }
    // Budget exhausted: re-run propagation only and emit the partial grid.
    const partial = new Int8Array(this.W * this.H);
    this.propagate(partial, this.allLines());
    return partial;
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
  for (const id of ids) {
    let puzzle = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8"));
    } catch { puzzle = null; }
    if (!puzzle) continue;
    const { W, H, rowClues, colClues } = puzzle;
    const solver = new Solver(W, H, rowClues, colClues, 6000);
    const grid = solver.solve();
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
