// solve.js — a fast, exact drop-in for makefun-diff 1.0.0 (diff-speed-01).
//
// An independent implementation of the rule stated in the reference's header
// (vendor/makefun-diff/index.js): tokenize on "\n", intern lines to integer
// ids, trim the common prefix and suffix, run Myers's greedy forward search
// with the reference's exact tie-break (deletion wins a tie, no pruning of
// edge diagonals), backtrack through the stored V tables, and format the
// patch exactly as the reference does. It shares no code with the reference;
// the patch format is fixed by the bounty, so the formatting section
// necessarily mirrors its structure.
//
// Why it is fast where the reference is slow:
//   - Lines are compared as small integers, not strings, after one interning
//     pass over a Map (the same string always gets the same id).
//   - The search keeps every V_d in ONE flat Int32Array (level d at offset
//     d*d, diagonal k at d*d + k + d), storing oldPos + 2 so a fresh
//     zero-filled buffer already means "no path" — no fill pass, no
//     per-level arrays. The inner loop walks the diagonals with running
//     indices (no index arithmetic per cell), reuses the previous cell's
//     insertion predecessor as the next cell's deletion predecessor, and
//     peels the two edge diagonals out of the loop. The reference allocates
//     a fresh path object (and often a component object) for every cell.
//   - The patch is built by pushing pieces into one array and a single
//     join; no per-line string is built.
//   - No work is cached across cases; run() is pure per input.

/** The patch's first word. */
const FORMAT = 'makefun-diff/1';

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

/** Run kinds, internal (the patch writes them as '=', '-', '+'). */
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** No path on a diagonal: the trace stores oldPos + 2, so 0 means "no path" (a real oldPos is >= -1, hence stored >= 1). */
const NONE = 0;

/**
 * A text's lines, each with its "\n" (the last one without, when the text
 * does not end in one). The empty text has no lines; "\n" has one, empty.
 */
function tokenize(text) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const lines = [];
  for (let i = 0; i < last; i++) lines.push(parts[i] + '\n');
  if (parts[last] !== '') lines.push(parts[last]);
  return lines;
}

/**
 * Grow a flat trace array to hold at least `need` entries. The trace stores
 * oldPos + 2 (so 0 means "no path"), and a fresh Int32Array is zero-filled,
 * so no fill pass is ever needed. A top-level function (not a closure) so
 * the caller's trace reference stays a plain local the optimiser can keep
 * in a register.
 */
function growTrace(T, need) {
  if (need <= T.length) return T;
  let nc = T.length;
  while (nc < need) nc *= 2;
  const NT = new Int32Array(nc);
  NT.set(T);
  return NT;
}

/**
 * The runs of the edit script of the middle slices a (length N) into b
 * (length M): [{ kind, count }] in order, kinds KEEP / DELETE / INSERT.
 * Positions are last-consumed indices (-1 = none), a diagonal is k = x - y.
 *
 * Forward pass: for d = 0, 1, 2, ... and each diagonal k = -d..d in steps of
 * 2, the furthest point of d edits on k is one old line past the (d-1)-point
 * on k-1 (a deletion) or one new line past the (d-1)-point on k+1 (an
 * insertion), whichever lies further into the old text, the deletion when
 * both reach the same point; a move past the end of either text is no
 * candidate, and no diagonal is pruned. From that point the path follows
 * every line equal in both texts as far as it can (the snake). The first
 * (d, k) in d-ascending, k-ascending order whose post-snake point reaches
 * both ends is the script. Every V_d is stored in the flat trace for the
 * backtrack.
 */
function myersForward(a, b, N, M) {
  // The forward search only: returns { D, kFinal, T }. Kept free of
  // allocations (no objects, no closures) so the optimiser can hold it
  // in its hottest form for the whole search.
  // Flat trace: level d occupies [d*d, d*d + 2d]; diagonal k at d*d + k + d.
  // One allocation covers D <= 4095 (2^24 entries); larger searches grow
  // it by doubling, copy only.
  // The search can only finish on diagonal kEnd = N - M (the only diagonal
  // reaching both ends), so only that diagonal is termination-checked.
  let T = new Int32Array(1 << 24);
  const kEnd = N - M;

  // d = 0: the snake from (-1, -1) on diagonal 0.
  let x = -1;
  let y = -1;
  while (x + 1 < N && y + 1 < M && a[x + 1] === b[y + 1]) { x++; y++; }
  T[0] = x + 2;

  let D = 0;
  let kFinal = 0;
  if (x + 1 < N || y + 1 < M) {
    let found = false;
    for (let d = 1; !found; d++) {
      if (d > N + M) throw new Error('makefun-diff: the search ended without reaching both ends');
      T = growTrace(T, (d + 1) * (d + 1)); // indices up to d*d + 2d = (d+1)^2 - 1
      const basePrev = (d - 1) * (d - 1);
      const base = d * d;

      // Diagonal k = -d (left edge): only the insertion from V[d-1][-d+1],
      // which sits at basePrev + 0.
      let vAddStored = T[basePrev];
      let vAdd = vAddStored - 2;
      let nx;
      let ny;
      if (vAddStored !== NONE && vAdd + d < M) {
        nx = vAdd;
        ny = nx + d; // y = x - k, k = -d
        while (nx + 1 < N && ny + 1 < M && a[nx + 1] === b[ny + 1]) { nx++; ny++; }
        T[base] = nx + 2;
        if (kEnd === -d && nx + 1 >= N && ny + 1 >= M) {
          D = d;
          kFinal = -d;
          found = true;
        }
      }
      // The insertion predecessor just read is the deletion predecessor of
      // the next diagonal (k = -d+2): carry it, and the running indices.
      let vRem = vAdd;
      let vRemStored = vAddStored;
      let idxAdd = basePrev + 2; // V[d-1][k+1] for k = -d+2
      let idxW = base + 2; // V[d][k] for k = -d+2
      // Interior diagonals k = -d+2 .. d-2, step 2.
      for (let k = -d + 2; k <= d - 2 && !found; k += 2) {
        vAddStored = T[idxAdd];
        vAdd = vAddStored - 2;
        const canRemove = vRemStored !== NONE && vRem + 1 < N;
        const canAdd = vAddStored !== NONE && vAdd - k < M;
        if (canRemove || canAdd) {
          // Deletion when further into the old text, and on a tie.
          if (canRemove && (!canAdd || vRem + 1 >= vAdd)) nx = vRem + 1;
          else nx = vAdd;
          ny = nx - k;
          while (nx + 1 < N && ny + 1 < M && a[nx + 1] === b[ny + 1]) { nx++; ny++; }
          T[idxW] = nx + 2;
          if (k === kEnd && nx + 1 >= N && ny + 1 >= M) {
            D = d;
            kFinal = k;
            found = true;
          }
        }
        vRem = vAdd;
        vRemStored = vAddStored;
        idxAdd += 2;
        idxW += 2;
      }
      // Diagonal k = d (right edge): only the deletion from V[d-1][d-1],
      // which is the carried vRem.
      if (!found) {
        if (vRemStored !== NONE && vRem + 1 < N) {
          nx = vRem + 1;
          ny = nx - d; // y = x - k, k = d
          while (nx + 1 < N && ny + 1 < M && a[nx + 1] === b[ny + 1]) { nx++; ny++; }
          T[base + 2 * d] = nx + 2;
          if (kEnd === d && nx + 1 >= N && ny + 1 >= M) {
            D = d;
            kFinal = d;
            found = true;
          }
        }
      }
    }
  }

  return { D, kFinal, T };
}

function myersBacktrack(T, D, kFinal, N, M) {
  // Backtrack from (D, kFinal, x = V_D[kFinal]), re-deriving each step's
  // choice from V[d-1] with the same rule as the forward pass.
  const rev = []; // runs in reverse order
  let d = D;
  let k = kFinal;
  let x = T[D * D + kFinal + D] - 2;
  while (d > 0) {
    const basePrev = (d - 1) * (d - 1);
    let canRemove = false;
    let canAdd = false;
    let vRem = 0;
    let vAdd = 0;
    if (k > -d) {
      const s = T[basePrev + k + d - 2];
      if (s !== NONE) {
        vRem = s - 2;
        if (vRem + 1 < N) canRemove = true;
      }
    }
    if (k < d) {
      const s = T[basePrev + k + d];
      if (s !== NONE) {
        vAdd = s - 2;
        if (vAdd - k < M) canAdd = true;
      }
    }
    const deletion = canRemove && (!canAdd || vRem + 1 >= vAdd);
    const prevK = deletion ? k - 1 : k + 1;
    const px = T[basePrev + prevK + d - 1] - 2;
    const xEdit = deletion ? px + 1 : px;
    // The snake ran from (xEdit, xEdit - k) to (x, x - k): keep x - xEdit.
    const keep = x - xEdit;
    if (keep > 0) rev.push({ kind: KEEP, count: keep });
    // The single edit: delete a[px + 1], or insert b[px - k].
    rev.push({ kind: deletion ? DELETE : INSERT, count: 1 });
    d--;
    k = prevK;
    x = px;
  }
  // d = 0: the initial snake from (-1, -1) to x.
  if (x + 1 > 0) rev.push({ kind: KEEP, count: x + 1 });
  rev.reverse();

  // Merge adjacent runs of the same kind.
  const runs = [];
  for (const r of rev) {
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === r.kind) last.count += r.count;
    else runs.push({ kind: r.kind, count: r.count });
  }
  return runs;
}

/** The runs of the edit script: forward search, then backtrack. */
function myersRuns(a, b, N, M) {
  const f = myersForward(a, b, N, M);
  return myersBacktrack(f.T, f.D, f.kFinal, N, M);
}

/** make.fun's own patch of oldText into newText, by the header's rule. */
function diffPatch(oldText, newText) {
  const a = tokenize(oldText);
  const b = tokenize(newText);
  const n = a.length;
  const m = b.length;

  // Intern both texts' lines to integer ids (same string -> same id).
  const ids = new Map();
  let nextId = 0;
  const A = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const s = a[i];
    let id = ids.get(s);
    if (id === undefined) {
      id = nextId++;
      ids.set(s, id);
    }
    A[i] = id;
  }
  const B = new Int32Array(m);
  for (let j = 0; j < m; j++) {
    const s = b[j];
    let id = ids.get(s);
    if (id === undefined) {
      id = nextId++;
      ids.set(s, id);
    }
    B[j] = id;
  }

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(...myersRuns(A.subarray(prefix, n - suffix), B.subarray(prefix, m - suffix), n - prefix - suffix, m - prefix - suffix));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two
  // kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  // The patch, built as pieces and joined once. A line that ends its file
  // without a newline is written with one and followed by a line "%".
  // (pushLine is inlined: a line ending in "\n" goes as [op, line], else
  // as [op, line, "\n%\n"], so no per-line string is built.)
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) {
        const line = a[at];
        if (line.endsWith('\n')) out.push('=', line);
        else out.push('=', line, '\n%\n');
      }
      for (let i = 0; i < c.dels; i++) {
        const line = a[c.o + i];
        if (line.endsWith('\n')) out.push('-', line);
        else out.push('-', line, '\n%\n');
      }
      for (let i = 0; i < c.ins; i++) {
        const line = b[c.p + i];
        if (line.endsWith('\n')) out.push('+', line);
        else out.push('+', line, '\n%\n');
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) {
      const line = a[at];
      if (line.endsWith('\n')) out.push('=', line);
      else out.push('=', line, '\n%\n');
    }
  }
  return out.join('');
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  return diffPatch(input.old, input.new);
}
