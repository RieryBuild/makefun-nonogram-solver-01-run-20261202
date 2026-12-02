// Nonogram solver — make.fun "Build the best nonogram solver, 2 December 2026".
// Pure Node 22, no dependencies, no network, no wall-clock reads.
// Deterministic: every budget is a counter of line solves, never time.
//
// Method (v1): exact line DP (forward/backward feasibility over block
// placements) + propagation to a fixed point + depth-first search that
// branches on whole lines (the line with the fewest placements, placements
// enumerated) and falls back to branching on single cells. v2 adds
// belief-propagation decimation for the 60-70 tier (see NOTES in gate-run.md).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(lines[1 + y] === '0' ? [] : lines[1 + y].split(' ').map(Number));
  for (let x = 0; x < W; x++) cols.push(lines[1 + H + x] === '0' ? [] : lines[1 + H + x].split(' ').map(Number));
  return { W, H, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solver. Scratch buffers are reused across calls (no allocation in
// the hot loop). L <= 70, k <= 35 in this competition.
// ---------------------------------------------------------------------------
class LineCtx {
  constructor(maxL, maxK) {
    this.maxL = maxL;
    this.maxK = maxK;
    // fwd[(k+1) * (L+1)], bwd[(k+1) * (L+2)] feasibility (0/1)
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    // counting DP (floats, capped) for placement counts / marginals
    this.fwdC = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwdC = new Float64Array((maxK + 1) * (maxL + 2));
    this.out = new Int8Array(maxL);
    this.fillCnt = new Float64Array(maxL);
    this.canFill = new Uint8Array(maxL);
    this.canEmpty = new Uint8Array(maxL);
    this.diffI = new Int32Array(maxL + 1); // diff array for solveLine canFill
  }
}

// Exact line solve: writes the cells every consistent placement agrees on
// into out. Returns false on contradiction. Counts one unit of work.
function solveLine(line, clue, out, ctx) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = ctx.fwd;
  const bwd = ctx.bwd;
  const preE = ctx.preE;
  const preF = ctx.preF;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // never written by the loop below; stale reuse would corrupt it
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && preE[i] - preE[s] === 0) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preF[L] - preF[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // never written by the loop below; stale reuse would corrupt it
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && preE[e] - preE[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some split j with fwd[j][c] && bwd[j][c+1]
  // canEmpty[c]: some split j with fwd[j][c] && bwd[j][c+1]
  // canFill[c]: some block j placed [s, s+len) covering c, feasible both sides.
  // canFill via a diff array: O(k*L) instead of marking every cell of every placement.
  const canEmpty = ctx.canEmpty;
  const canFill = ctx.canFill;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    canFill[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const diffI = ctx.diffI;
  for (let c = 0; c <= L; c++) diffI[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      diffI[s]++;
      diffI[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diffI[c];
    canFill[c] = run > 0 ? 1 : 0;
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === F) { out[c] = F; continue; }
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Placement count + per-cell fill counts for one line (Float64, uncapped:
// counts stay far below 2^53 here, and only ratios / the <=64 test matter).
// Used only at branch points, never in the propagation hot loop.
function lineStats(line, clue, ctx) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = ctx.fwdC;
  const bwd = ctx.bwdC;
  const preE = ctx.preE;
  const preF = ctx.preF;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // never written below; stale reuse would corrupt it
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * (line[i - 1] !== F ? 1 : 0);
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== F) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return { total: 0, fill: ctx.fillCnt };
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // never written below; stale reuse would corrupt it
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1] * (line[i] !== F ? 1 : 0);
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== F) v += bwd[next + e + 1];
      }
      bwd[base + i] = v;
    }
  }
  // fill[c] = sum over (j, s) placements covering c of fwd * bwd, via diff array
  const fill = ctx.fillCnt;
  for (let c = 0; c < L; c++) fill[c] = 0;
  const diff = ctx.diff;
  for (let c = 0; c <= L; c++) diff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== F ? fwd[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== F ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const w = left * right;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    fill[c] = run;
  }
  return { total, fill };
}

// Enumerate all placements of a line consistent with its current state.
// Returns an array of Int8Array line states (length L). Caller caps count.
function enumPlacements(line, clue, out, maxCount) {
  const L = line.length;
  const k = clue.length;
  const placed = [];
  const cur = new Int8Array(L).fill(E);
  // minimum length needed for blocks j..k-1 starting at pos
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  function rec(j, pos) {
    if (placed.length >= maxCount) return;
    if (j === k) {
      // rest must contain no FILLED
      for (let c = pos; c < L; c++) if (line[c] === F) return;
      placed.push(Int8Array.from(cur));
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L && s + minLen[j] <= L; s++) {
      // cells [pos, s) must contain no FILLED
      let bad = false;
      for (let c = pos; c < s; c++) if (line[c] === F) { bad = true; break; }
      if (bad) break; // further s only extends the empty run past a FILLED cell
      // block [s, s+len) must contain no EMPTY
      for (let c = s; c < s + len; c++) if (line[c] === E) { bad = true; break; }
      if (bad) continue;
      for (let c = s; c < s + len; c++) cur[c] = F;
      const nextPos = s + len + 1;
      // separator cell must not be FILLED (unless last block)
      if (j < k - 1 && s + len < L && line[s + len] === F) { for (let c = s; c < s + len; c++) cur[c] = E; continue; }
      rec(j + 1, nextPos);
      for (let c = s; c < s + len; c++) cur[c] = E;
      if (placed.length >= maxCount) return;
    }
  }
  rec(0, 0);
  return placed;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point. work is {n} — a deterministic counter.
// seedRows/seedCols: line indices to start dirty (null = all lines dirty).
// Buffers live on ctx and are reused (propagate is never re-entrant).
// ---------------------------------------------------------------------------
function propagate(p, grid, ctx, work, seedRows = null, seedCols = null) {
  const { W, H, rows, cols } = p;
  const rowDirty = ctx.rowDirty;
  const colDirty = ctx.colDirty;
  const rowBuf = ctx.rowBuf;
  const colBuf = ctx.colBuf;
  const rowOut = ctx.out; // length >= max(W,H)
  const colOut = ctx.out2;
  rowDirty.fill(0);
  colDirty.fill(0);
  if (seedRows === null) rowDirty.fill(1, 0, H);
  else for (const y of seedRows) rowDirty[y] = 1;
  if (seedCols === null) colDirty.fill(1, 0, W);
  else for (const x of seedCols) colDirty[x] = 1;
  for (;;) {
    let more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === U) unk++; }
      if (unk === 0) continue;
      work.n++;
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut, ctx)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === U) unk++; }
      if (unk === 0) continue;
      work.n++;
      if (!solveLine(colBuf.subarray(0, H), cols[x], colOut, ctx)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
    if (!more) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  // A full grid is solved ONLY if every line still fits its clue: a line
  // whose last cell was set by a crossing line is never re-solved above
  // (it has no unknowns left), so verify explicitly. Without this, a
  // wrong decimation/probe fix can pass as 'solved' on a bad grid.
  return verifyGrid(p, grid) ? 'solved' : 'contradiction';
}

// Whether a full grid satisfies every row and column clue.
function verifyGrid(p, grid) {
  const { W, H, rows, cols } = p;
  for (let y = 0; y < H; y++) {
    const clue = rows[y];
    let bi = 0;
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === F) run++;
      else if (run > 0) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; run = 0; }
    }
    if (run > 0) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; }
    if (bi !== clue.length) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue = cols[x];
    let bi = 0;
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === F) run++;
      else if (run > 0) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; run = 0; }
    }
    if (run > 0) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; }
    if (bi !== clue.length) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Probing: try each candidate cell both ways with propagation only; a value
// that contradicts is ruled out, cells both trials agree on are set.
// Returns 'solved' | 'contradiction' | 'stuck' | 'moved' | 'budget'.
// Candidate cells come from the most constrained lines, capped per pass.
// ---------------------------------------------------------------------------
const PROBE_MAX_TRIALS = 100000;

function probe(p, grid, ctx, work, budget) {
  const { W, H } = p;
  // candidate cells: unknowns on the lines with the fewest unknowns
  const cand = [];
  const lineUnk = (isRow, idx, len) => {
    let n = 0;
    let first = -1;
    for (let c = 0; c < len; c++) {
      const v = grid[isRow ? idx * W + c : c * W + idx];
      if (v === U) { n++; if (first < 0) first = c; }
    }
    return { n, first };
  };
  const lines = [];
  for (let y = 0; y < H; y++) { const r = lineUnk(true, y, W); if (r.n > 0) lines.push({ isRow: true, idx: y, n: r.n }); }
  for (let x = 0; x < W; x++) { const r = lineUnk(false, x, H); if (r.n > 0) lines.push({ isRow: false, idx: x, n: r.n }); }
  lines.sort((a, b) => a.n - b.n);
  const seen = new Set();
  for (const ln of lines) {
    if (cand.length >= PROBE_MAX_TRIALS) break;
    const len = ln.isRow ? W : H;
    for (let c = 0; c < len && cand.length < PROBE_MAX_TRIALS; c++) {
      const cell = ln.isRow ? ln.idx * W + c : c * W + ln.idx;
      if (grid[cell] === U && !seen.has(cell)) { seen.add(cell); cand.push(cell); }
    }
  }
  let moved = false;
  for (const cell of cand) {
    if (work.n > budget) return 'budget';
    if (grid[cell] !== U) continue;
    const y = (cell / W) | 0;
    const x = cell % W;
    const results = [];
    for (const v of [F, E]) {
      const g = grid.slice();
      g[cell] = v;
      const st = propagate(p, g, ctx, work, [y], [x]);
      if (work.n > budget) return 'budget';
      results.push({ st, g });
      if (st === 'solved') { grid.set(g); return 'solved'; }
    }
    const [a, b] = results;
    if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
    if (a.st === 'contradiction') { grid.set(b.g); moved = true; }
    else if (b.st === 'contradiction') { grid.set(a.g); moved = true; }
    else {
      // cells both trials agree on are forced
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { grid[i] = a.g[i]; moved = true; }
      }
    }
  }
  return moved ? 'moved' : 'stuck';
}

// ---------------------------------------------------------------------------
// Search: DFS over line placements, then single cells. Deterministic.
// ---------------------------------------------------------------------------
const LINE_BRANCH_MAX = 8; // branch on a whole line only when placements <= this

function pickBranch(p, grid, ctx) {
  const { W, H, rows, cols } = p;
  const lineBuf = ctx.rowBuf;
  // cheap pass: unknown count per line; stats only for the few smallest
  const cands = [];
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === U) unk++;
    if (unk > 0) cands.push({ isRow: true, idx: y, unk, len: W });
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === U) unk++;
    if (unk > 0) cands.push({ isRow: false, idx: x, unk, len: H });
  }
  cands.sort((a, b) => a.unk - b.unk);
  let best = null; // {isRow, idx, total, fill, len}
  for (const c of cands.slice(0, 6)) {
    for (let i = 0; i < c.len; i++) lineBuf[i] = grid[c.isRow ? c.idx * W + i : i * W + c.idx];
    const clue = c.isRow ? rows[c.idx] : cols[c.idx];
    const st = lineStats(lineBuf.subarray(0, c.len), clue, ctx);
    if (st.total === 0) continue; // contradiction handled by propagation; ignore here
    if (!best || st.total < best.total || (st.total === best.total && c.unk < best.unk)) {
      best = { isRow: c.isRow, idx: c.idx, total: st.total, unk: c.unk, len: c.len, fill: Float64Array.from(st.fill.subarray(0, c.len)) };
    }
  }
  return best;
}

const PROBE_DEPTH = 1000000;

function dfs(p, grid, ctx, work, budget, depth, lean = false) {
  if (work.n > budget) return 'budget';
  const st = propagate(p, grid, ctx, work);
  if (work.n > budget) return 'budget';
  if (st === 'solved') return 'solved';
  if (st === 'contradiction') return 'dead';
  return dfsContinue(p, grid, ctx, work, budget, depth, lean);
}

// DFS entry that propagates from seeded dirty lines (the changed cells'
// crossing lines) instead of re-solving every line.
// lineIsRow: true = a row was set, false = a column was set, null = one cell.
function dfsSeeded(p, grid, ctx, work, budget, depth, lineIsRow, changed, lean = false) {
  if (work.n > budget) return 'budget';
  const { W } = p;
  let seedRows = [];
  let seedCols = [];
  const seen = new Set();
  if (lineIsRow === true) {
    for (const cell of changed) { const x = cell % W; if (!seen.has(x)) { seen.add(x); seedCols.push(x); } }
  } else if (lineIsRow === false) {
    for (const cell of changed) { const y = (cell / W) | 0; if (!seen.has(y)) { seen.add(y); seedRows.push(y); } }
  } else {
    const cell = changed[0];
    seedRows = [(cell / W) | 0];
    seedCols = [cell % W];
  }
  const st = propagate(p, grid, ctx, work, seedRows, seedCols);
  if (work.n > budget) return 'budget';
  if (st === 'solved') return 'solved';
  if (st === 'contradiction') return 'dead';
  return dfsContinue(p, grid, ctx, work, budget, depth, lean);
}

// Shared tail of dfs after propagation: probe (shallow) then branch.
// Lean mode (big tier): probing is useless where propagation settles ~0 cells
// (it costs O(unknowns) propagations a node and finds nothing), so it is
// skipped; the branch cell is the MOST certain (succeed-first) instead of the
// most uncertain, since a solution is known to exist and the marginals are
// the only guide to it.
function dfsContinue(p, grid, ctx, work, budget, depth, lean = false) {
  if (!lean && depth <= PROBE_DEPTH) {
    for (;;) {
      const pr = probe(p, grid, ctx, work, budget);
      if (pr === 'budget') return 'budget';
      if (pr === 'solved') return 'solved';
      if (pr === 'contradiction') return 'dead';
      if (pr === 'stuck') break;
      const st = propagate(p, grid, ctx, work);
      if (work.n > budget) return 'budget';
      if (st === 'solved') return 'solved';
      if (st === 'contradiction') return 'dead';
      if (st === 'stuck') break;
    }
  }
  const br = pickBranch(p, grid, ctx);
  if (!br) return 'dead';
  const { W } = p;
  if (br.total <= LINE_BRANCH_MAX) {
    const lineBuf = new Int8Array(br.len);
    const clue = br.isRow ? p.rows[br.idx] : p.cols[br.idx];
    for (let c = 0; c < br.len; c++) lineBuf[c] = grid[br.isRow ? br.idx * W + c : c * W + br.idx];
    const placements = enumPlacements(lineBuf, clue, ctx, LINE_BRANCH_MAX);
    for (const pl of placements) {
      const g = grid.slice();
      const changed = [];
      for (let c = 0; c < br.len; c++) {
        const cell = br.isRow ? br.idx * W + c : c * W + br.idx;
        if (g[cell] !== pl[c]) { g[cell] = pl[c]; changed.push(cell); }
      }
      const r = dfsSeeded(p, g, ctx, work, budget, depth + 1, br.isRow, changed, lean);
      if (r === 'solved') { grid.set(g); return 'solved'; }
      if (r === 'budget') return 'budget';
    }
    return 'dead';
  }
  let cell = -1;
  let cellProb = 0.5;
  let bestScore = -1;
  for (let c = 0; c < br.len; c++) {
    const v = grid[br.isRow ? br.idx * W + c : c * W + br.idx];
    if (v !== U) continue;
    const pr = br.fill[c] / br.total;
    // Lean: most certain cell (succeed-first). Probe mode: most uncertain
    // (fail-first, to find contradictions early).
    const score = lean ? Math.abs(pr - 0.5) : 0.5 - Math.abs(pr - 0.5);
    if (score > bestScore) { bestScore = score; cell = br.isRow ? br.idx * W + c : c * W + br.idx; cellProb = pr; }
  }
  if (cell < 0) return 'dead';
  for (const v of cellProb >= 0.5 ? [F, E] : [E, F]) {
    const g = grid.slice();
    g[cell] = v;
    const r = dfsSeeded(p, g, ctx, work, budget, depth + 1, null, [cell], lean);
    if (r === 'solved') { grid.set(g); return 'solved'; }
    if (r === 'budget') return 'budget';
  }
  return 'dead';
}

// ---------------------------------------------------------------------------
// Belief propagation + agreement decimation (v2 engine for the 60-70 tier).
//
// The exact search + probing cracks the small/medium tiers but stalls on
// the big random puzzles (line solving settles ~2 cells of 4000; probing
// cannot prune the tree). BP computes per-cell fill marginals by loopy
// message passing between row and column factors (each factor's message is
// the weighted forward-backward marginal over its placements, the weights
// being the other direction's beliefs), then decimation fixes the cells
// where rows and columns AGREE strongly, and repeats. Deterministic:
// fixed sweep counts, fixed batch order, work counted in line-solve units.
// ---------------------------------------------------------------------------
const BP_CLAMP_LO = 1e-3;
const BP_CLAMP_HI = 1 - 1e-3;
const BP_MSG_MIN = 1e-4; // odds clamp for outgoing messages
const BP_MSG_MAX = 1e4;
const BP_DAMP = 0.5; // message damping in log-odds
const BP_SWEEPS = 8;
const BP_EPS = 1e-3;

function clampP(p) { return p < BP_CLAMP_LO ? BP_CLAMP_LO : p > BP_CLAMP_HI ? BP_CLAMP_HI : p; }
function odds(p) { return p / (1 - p); }

// Weighted line marginals: P(cell filled | clue, priors) via forward-backward
// over placements, weights = product of priors. Feasibility of decided
// cells is enforced structurally (skip needs cell != FILLED, blocks need no
// EMPTY in span). Returns {ok, marg} (marg into ctx.marg).
function lineMarginals(line, clue, prior, ctx) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = ctx.fwdW;
  const bwd = ctx.bwdW;
  const preE = ctx.preE;
  const preF = ctx.preF;
  const preP = ctx.preP;
  const preQ = ctx.preQ;
  preE[0] = 0; preF[0] = 0; preP[0] = 1; preQ[0] = 1;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
    preP[i + 1] = preP[i] * prior[i];
    preQ[i + 1] = preQ[i] * (1 - prior[i]);
  }
  const prodP = (a, b) => preP[b] / preP[a];
  // fwd[j][i]: weight of first j blocks in [0, i), factors for all cells in [0, i)
  for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? preQ[i] : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * (1 - prior[i - 1]);
      if (line[i - 1] === F) v = 0; // a FILLED cell cannot be skipped (empty)
      const s = i - len;
      if (s >= 0 && preE[i] - preE[s] === 0) {
        if (j === 1) v += fwd[s] * prodP(s, i);
        else if (s >= 1 && line[s - 1] !== F) v += fwd[prev + s - 1] * (1 - prior[s - 1]) * prodP(s, i);
      }
      fwd[base + i] = v;
    }
  }
  const Z = fwd[k * W1 + L];
  if (Z === 0) return { ok: false };
  // bwd[j][i]: weight of blocks j..k-1 in [i, L), factors for cells in [i, L)
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preF[L] - preF[i] === 0 ? preQ[L] / preQ[i] : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1] * (1 - prior[i]);
      if (line[i] === F) v = 0;
      const e = i + len;
      if (e <= L && preE[e] - preE[i] === 0) {
        if (j === k - 1) v += prodP(i, e) * bwd[k * W2 + e];
        else if (e < L && line[e] !== F) v += prodP(i, e) * (1 - prior[e]) * bwd[next + e + 1];
      }
      bwd[base + i] = v;
    }
  }
  // marginals via diff array: each (j, s) placement contributes w to [s, e)
  const diff = ctx.diffW;
  for (let c = 0; c <= L; c++) diff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (preE[s + len] - preE[s] !== 0) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== F ? fwd[j * W1 + s - 1] * (1 - prior[s - 1]) : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== F ? bwd[(j + 1) * W2 + e + 1] * (1 - prior[e]) : 0;
      if (right === 0) continue;
      const w = left * prodP(s, e) * right;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  const marg = ctx.marg;
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    let m = run / Z;
    if (m < 0) m = 0;
    if (m > 1) m = 1;
    marg[c] = m;
  }
  return { ok: true, marg };
}

// One BP sweep: rows from column messages, then columns from row messages.
// rowP/colP hold the outgoing message probabilities per cell. Returns
// {ok, maxDelta} (delta in log-odds).
function bpSweep(p, grid, rowP, colP, ctx) {
  const { W, H, rows, cols } = p;
  let maxDelta = 0;
  const prior = ctx.prior;
  const lineBuf = ctx.rowBuf;
  // rows: prior = column message
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) { prior[x] = clampP(colP[y * W + x]); lineBuf[x] = grid[y * W + x]; if (lineBuf[x] === U) unk++; }
    if (unk === 0) {
      // Decided line: no marginals to compute; messages are the decided values.
      for (let x = 0; x < W; x++) rowP[y * W + x] = grid[y * W + x] === F ? 1 : 0;
      continue;
    }
    const r = lineMarginals(lineBuf.subarray(0, W), rows[y], prior, ctx);
    if (!r.ok) return { ok: false, maxDelta: 0 };
    for (let x = 0; x < W; x++) {
      const cell = y * W + x;
      if (grid[cell] !== U) { rowP[cell] = grid[cell] === F ? 1 : 0; continue; }
      // outgoing odds = posterior odds / prior odds (exclude own contribution)
      let o = odds(r.marg[x]) / odds(prior[x]);
      if (o < BP_MSG_MIN) o = BP_MSG_MIN;
      if (o > BP_MSG_MAX) o = BP_MSG_MAX;
      const oldLo = Math.log(odds(rowP[cell]));
      const newLo = BP_DAMP * oldLo + (1 - BP_DAMP) * Math.log(o);
      const np = 1 / (1 + Math.exp(-newLo));
      maxDelta = Math.max(maxDelta, Math.abs(newLo - oldLo));
      rowP[cell] = np;
    }
  }
  // columns: prior = row message
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) { prior[y] = clampP(rowP[y * W + x]); lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === U) unk++; }
    if (unk === 0) {
      for (let y = 0; y < H; y++) colP[y * W + x] = grid[y * W + x] === F ? 1 : 0;
      continue;
    }
    const r = lineMarginals(lineBuf.subarray(0, H), cols[x], prior, ctx);
    if (!r.ok) return { ok: false, maxDelta: 0 };
    for (let y = 0; y < H; y++) {
      const cell = y * W + x;
      if (grid[cell] !== U) { colP[cell] = grid[cell] === F ? 1 : 0; continue; }
      let o = odds(r.marg[y]) / odds(prior[y]);
      if (o < BP_MSG_MIN) o = BP_MSG_MIN;
      if (o > BP_MSG_MAX) o = BP_MSG_MAX;
      const oldLo = Math.log(odds(colP[cell]));
      const newLo = BP_DAMP * oldLo + (1 - BP_DAMP) * Math.log(o);
      const np = 1 / (1 + Math.exp(-newLo));
      maxDelta = Math.max(maxDelta, Math.abs(newLo - oldLo));
      colP[cell] = np;
    }
  }
  return { ok: true, maxDelta };
}

// Agreement decimation on a copy of the grid. Returns {status, grid} where
// status is 'solved' | 'stuck' | 'contradiction' | 'budget'. The caller's
// grid is untouched; on 'stuck' the returned grid is the decimated one
// (usually much reduced) for the exact search to finish.
function bpDecimate(p, gridIn, ctx, work, budget, opts = {}) {
  const CERT = opts.cert ?? 0.35; // min |marginal-0.5| agreement to fix a cell
  const BATCH_FRAC = opts.batchFrac ?? 0.05; // fraction of unknowns fixed per round
  const { W, H } = p;
  const grid = gridIn.slice();
  const rowP = new Float64Array(W * H).fill(0.5);
  const colP = new Float64Array(W * H).fill(0.5);
  const MAX_ROUNDS = 60;
  for (let round = 0; round < MAX_ROUNDS; round++) {
    let ok = true;
    for (let s = 0; s < BP_SWEEPS; s++) {
      const r = bpSweep(p, grid, rowP, colP, ctx);
      work.n += W + H; // one sweep costs a line solve per line: budget units
      if (!r.ok) { ok = false; break; }
      if (work.n > budget) return { status: 'budget', grid };
      if (r.maxDelta < BP_EPS) break;
    }
    if (!ok) return { status: 'contradiction', grid };
    // candidates: unknown cells where rows and columns agree strongly
    const cands = [];
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== U) continue;
      unknown++;
      const rp = rowP[i];
      const cp = colP[i];
      if ((rp - 0.5) * (cp - 0.5) <= 0) continue; // disagree: skip
      const cert = Math.min(Math.abs(rp - 0.5), Math.abs(cp - 0.5));
      if (cert < CERT) continue;
      const o = odds(rp) * odds(cp);
      const pb = o / (1 + o);
      cands.push({ i, pb, cert });
    }
    if (cands.length === 0) return { status: 'stuck', grid };
    cands.sort((a, b) => b.cert - a.cert || a.i - b.i);
    const batch = cands.slice(0, Math.max(1, Math.floor(unknown * BATCH_FRAC)));
    // try the batch; halve on contradiction (keep the most certain)
    let b = batch;
    let accepted = false;
    while (b.length >= 1) {
      const g = grid.slice();
      for (const c of b) g[c.i] = c.pb >= 0.5 ? F : E;
      const st = propagate(p, g, ctx, work);
      if (work.n > budget) return { status: 'budget', grid };
      if (st === 'solved') return { status: 'solved', grid: g };
      if (st === 'stuck') { grid.set(g); accepted = true; break; }
      if (b.length === 1) {
        // the single most-certain cell contradicts: force the other value
        const c = b[0];
        grid[c.i] = c.pb >= 0.5 ? E : F;
        const st2 = propagate(p, grid, ctx, work);
        if (work.n > budget) return { status: 'budget', grid };
        if (st2 === 'solved') return { status: 'solved', grid };
        if (st2 === 'contradiction') return { status: 'contradiction', grid };
        accepted = true;
        break;
      }
      b = b.slice(0, Math.max(1, (b.length / 2) | 0));
    }
    if (!accepted) return { status: 'contradiction', grid };
  }
  return { status: 'stuck', grid };
}

// ---------------------------------------------------------------------------
// Per-puzzle driver: propagate, then DFS within a deterministic work budget.
// ---------------------------------------------------------------------------
function solvePuzzle(p, budget) {
  const maxL = Math.max(p.W, p.H);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  const ctx = new LineCtx(maxL, maxK);
  ctx.preE = new Int32Array(maxL + 1);
  ctx.preF = new Int32Array(maxL + 1);
  ctx.out2 = new Int8Array(maxL);
  ctx.diff = new Float64Array(maxL + 1);
  ctx.rowBuf = new Int8Array(Math.max(p.W, p.H));
  ctx.colBuf = new Int8Array(Math.max(p.W, p.H));
  ctx.rowDirty = new Uint8Array(p.H);
  ctx.colDirty = new Uint8Array(p.W);
  ctx.fwdW = new Float64Array((maxK + 1) * (maxL + 2));
  ctx.bwdW = new Float64Array((maxK + 1) * (maxL + 2));
  ctx.preP = new Float64Array(maxL + 1);
  ctx.preQ = new Float64Array(maxL + 1);
  ctx.marg = new Float64Array(maxL);
  ctx.prior = new Float64Array(maxL);
  ctx.diffW = new Float64Array(maxL + 1);
  const grid = new Int8Array(p.W * p.H);
  const work = { n: 0 };
  const st = propagate(p, grid, ctx, work);
  if (st === 'solved') return { grid, solved: true, work: work.n };
  if (st === 'contradiction') return { grid, solved: false, work: work.n };
  if (p.W * p.H > 2500) {
    // Big tier: BP decimation first, then a LEAN exact search on the reduced
    // grid (no probing: it costs O(unknowns) propagations a node and finds
    // nothing where propagation settles ~0 cells). Decimation can POISON the
    // grid (BP converges confidently to the wrong of two symmetric local
    // configurations — fresh-set proof: 14 wrong cells on one puzzle, a
    // contradiction on another), so a decimated grid that will not solve is
    // returned as-is rather than trusted; the 'dead' fallback below is the
    // only case where the poison is PROVEN and the original grid is retried.
    const bp = bpDecimate(p, grid, ctx, work, Math.floor(budget * 0.4));
    if (bp.status === 'solved') return { grid: bp.grid, solved: true, work: work.n };
    if (bp.status === 'stuck') {
      const r = dfs(p, bp.grid, ctx, work, budget, 0, true);
      if (r === 'solved') return { grid: bp.grid, solved: true, work: work.n };
      // Decimation may have fixed a wrong cell ('dead' proves it): fall
      // back to the original grid with whatever budget remains.
      if (r === 'dead' && work.n < budget) {
        const r2 = dfs(p, grid, ctx, work, budget, 0, true);
        return { grid, solved: r2 === 'solved', work: work.n };
      }
      return { grid: bp.grid, solved: false, work: work.n };
    }
    // 'budget' or 'contradiction': lean search on the original grid.
    const r = dfs(p, grid, ctx, work, budget, 0, true);
    return { grid, solved: r === 'solved', work: work.n };
  }
  const r = dfs(p, grid, ctx, work, budget, 0);
  return { grid, solved: r === 'solved', work: work.n };
}

// ---------------------------------------------------------------------------
// Main: one wall budget in work units, shared across the set; small puzzles
// first (cheap certain points), unused budget rolls forward.
// ---------------------------------------------------------------------------
import { fileURLToPath } from 'node:url';

export function main() {
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget per puzzle by size tier (line solves). Calibrated so the
// whole set stays near ~20s on the build machine; see gate-run.md.
// The big tier gets a HARD per-puzzle cap (BIG_CAP): a big puzzle that does
// not solve burns its whole cap, and an equal fair share starves the medium
// tier instead (v4: a 200k global cap with fair-share gave i005 only 33k
// although it needs 50k, dropping the score to 700k). Small/medium puzzles
// take their tier budget (they use only what they need); big puzzles take
// at most BIG_CAP, which is far above what a solvable big puzzle needs
// (practice i007/i009 solve in 14k/21k) and bounds the waste on the
// poisoned ones. A GLOBAL cap is a safety net only.
const GLOBAL_WORK_CAP = 300000;
const BIG_CAP = 60000;
function budgetFor(cells) {
  if (cells <= 700) return 20000;
  if (cells <= 1300) return 80000;
  if (cells <= 2500) return 200000;
  return BIG_CAP;
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.p.W * a.p.H - b.p.W * b.p.H || (a.id < b.id ? -1 : 1));

let shared = 0; // rolled-forward unused budget (capped: see below)
let spent = 0; // total work spent on the set so far (global cap)
const DEBUG = process.env.MAKEFUN_DEBUG === '1';
for (const { id, p } of puzzles) {
  const remaining = Math.max(0, GLOBAL_WORK_CAP - spent);
  let cap = Math.min(budgetFor(p.W * p.H) + shared, remaining);
  if (p.W * p.H > 2500) cap = Math.min(cap, BIG_CAP); // roll-forward must not lift the big cap
  const t0 = DEBUG ? process.hrtime.bigint() : 0n;
  const { grid, solved, work } = solvePuzzle(p, cap);
  spent += work;
  shared = Math.min(150000, Math.max(0, cap - work));
  if (DEBUG) console.error(`${id} ${p.W}x${p.H} solved=${solved} work=${work} cap=${cap} ${Number(process.hrtime.bigint() - t0) / 1e6 | 0}ms`);
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === F ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
}

export { parsePuzzle, LineCtx, solveLine, lineStats, enumPlacements, propagate, dfs, solvePuzzle, lineMarginals, bpSweep, bpDecimate, verifyGrid, U, F, E };

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
