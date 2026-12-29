"""orders.py SHEETS ROWS.tsv OUT.tsv [SEEN.tsv]: the layer order each sheet reads in, from rowscore.py's table. A flattened roll has two halves, written on opposite sides of a stack whose normals all point one way: through the stack the order turns once.
  rows: the sheet's own rows of writing decide (over .2 in one order, over the other by .5 or more, t 2.5 or more, 8 windows or more). seen: read by eye from the maps, in SEEN (sheet, order).
  place: in a column of 128 voxels what lies beyond a sheet of the first half, seen from the turn, is of the first half too, and what lies beyond one of the second half of the second. Decided where that holds in 30% of the sheet's columns or more, 95% of them alike.
  Else unknown. First it checks that the sheets decided by themselves do turn once: prints the columns that break it. OUT: sheet, order, how, depth, cm2, rows fwd, rows rev, t."""
import collections, os, sys
import numpy as np, tifffile
S, T, O = sys.argv[1:4]; L = [l.split("\t") for l in open(T).read().split("\n")[1:] if l]; D = {}; H = {}
for l in L:
    f, r, t, n = float(l[3]), float(l[4]), float(l[9]), int(float(l[8]))
    if n >= 8 and abs(t) >= 2.5 and abs(r - f) >= .5 and max(r, f) > .2: D[l[0]] = "rev" if r > f else "fwd"; H[l[0]] = "rows"
C = collections.defaultdict(list); Q = {}
for l in L:
    a = np.stack([tifffile.imread(f"{S}/{l[0]}/{c}.tif")[::4, ::4] for c in "zyx"], -1).astype(float); p = a[(a >= 0).all(-1)]
    if not len(p): continue
    q, i = np.unique((p[:, [0, 2]] // 128).astype(int), axis=0, return_inverse=True); i = i.ravel(); m = np.bincount(i, p[:, 1]) / np.bincount(i); Q[l[0]] = list(zip(map(tuple, q), m))
    for u, y in Q[l[0]]: C[u].append((y, l[0]))
if len(sys.argv) > 4:
    for l in open(sys.argv[4]).read().split("\n")[1:]:
        if l: k, o = l.split("\t")[:2]; D[k] = o; H[k] = "seen"
own = dict(D); dp = {l[0]: float(l[1]) for l in L}; m = {o: np.mean([dp[k] for k in own if own[k] == o]) if o in own.values() else None for o in ("fwd", "rev")}
low = "fwd" if m["rev"] is None or m["fwd"] is not None and m["fwd"] < m["rev"] else "rev"; high = "rev" if low == "fwd" else "fwd"   # the half at small y
good = bad = 0
for u, v in C.items():
    v.sort(); t = [own[k] for _, k in v if k in own]
    for i in range(len(t) - 1): good += t[i] == t[i + 1] or t[i] == low; bad += t[i] == high and t[i + 1] == low
print("turns once: neighbours in a column that agree with it %d, against it %d; at small y: %s" % (good, bad, low))
for l in L:
    k = l[0]
    if k in own: continue
    v = collections.Counter()
    for u, y in Q.get(k, []):
        lo = any(j in own and own[j] == low and b >= y for b, j in C[u]); hi = any(j in own and own[j] == high and b <= y for b, j in C[u]); v[(low if lo else high) if lo != hi else "both" if lo else "none"] += 1
    n = len(Q.get(k, [])); g = v[low] + v[high]; o = low if v[low] > v[high] else high; ok = n and g >= .3 * n and v[o] >= .95 * (g + v["both"]); D[k] = o if ok else "unknown"; H[k] = "place" if ok else "columns %s" % dict(v)
open(O, "w", newline="\n").write("sheet\torder\thow\tdepth\tcm2\trows_fwd\trows_rev\tt\n" + "".join("\t".join([l[0], D[l[0]], H[l[0]], l[1], l[2], l[3], l[4], l[9]]) + "\n" for l in L))
c = collections.defaultdict(lambda: [0, 0.])
for l in L: h = H[l[0]].split(" ")[0] if D[l[0]] != "unknown" else "-"; c[D[l[0]], h][0] += 1; c[D[l[0]], h][1] += float(l[2])
for k, v in sorted(c.items()): print(*k, "%d sheets, %.0f cm2" % tuple(v))
