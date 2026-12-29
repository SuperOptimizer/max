"""lineorders.py SHEETS LINES.tsv OUT.tsv: the layer order of each sheet of a fragment that passed lines.py and pitch.py, in orders.py's columns. rows: it has lines itself (LINES's side). place: in 30% or more of its columns of 128 voxels the next sheets above AND below both have lines, and 95% of those agree on the side (ONE=1 in the environment: above or below, as in the first PHerc1756p, which main turned down; ROWS=1: no place at all, as in the second).
Else unknown: no labels. t: how far the better side is over its chance level."""
import collections, os, sys
import numpy as np, tifffile
S, T, O = sys.argv[1:4]; L = {l.split("\t")[0]: l.split("\t") for l in open(T).read().split("\n")[1:] if l}; K = [l.split("\t") for l in open(S + "/sheets.tsv").read().split("\n")[1:] if l]; C = {}; Y = {}
for r in K:
    a = np.stack([tifffile.imread(f"{S}/{r[0]}/{c}.tif")[::4, ::4] for c in "zyx"], -1).astype(float); p = a[(a >= 0).all(-1)]
    if not len(p): continue
    Y[r[0]] = p[:, 1].mean(); q, i = np.unique((p[:, [0, 2]] // 128).astype(int), axis=0, return_inverse=True); i = i.ravel(); m = np.bincount(i, p[:, 1]) / np.bincount(i)
    for u, y in zip(map(tuple, q), m): C.setdefault(u, []).append((y, r[0]))
V = collections.defaultdict(collections.Counter); own = {k: l[7] for k, l in L.items() if l[7] != "none"}
for c in C.values():
    c.sort()
    for i, (_, k) in enumerate(c): n = {own.get(c[j][1]) for j in (i - 1, i + 1) if 0 <= j < len(c)} - {None}; m = [own.get(c[j][1]) for j in (i - 1, i + 1) if 0 <= j < len(c)]; V[k]["none" if not n or os.environ.get("ROWS") or not os.environ.get("ONE") and (len(m) < 2 or None in m) else n.pop() if len(n) == 1 else "both"] += 1
y0, y1 = min(Y.values()), max(Y.values()); R = []; tot = collections.Counter(); cnt = collections.Counter()
for r in K:
    k = r[0]; v = V[k]; n = sum(v.values()); s = v["fwd"] + v["rev"] + v["both"]; b = max(("fwd", "rev"), key=lambda q: v[q]); l = L.get(k)
    o, h = (own[k], "rows") if k in own else (b, "place") if n and s / n >= .3 and v[b] / s >= .95 else ("unknown", "columns " + str(dict(v)))
    R.append([k, o, h, "%.3f" % ((Y.get(k, y0) - y0) / max(y1 - y0, 1)), "%.3f" % float(r[4]), *(l[4:6] if l else ("nan", "nan")), "%.3f" % (max(float(l[4]), float(l[5])) - float(l[6])) if l else "0.000"]); tot[o, h.split()[0]] += float(r[4]); cnt[o, h.split()[0]] += 1
R.sort(key=lambda r: float(r[3])); open(O, "w", newline="\n").write("sheet\torder\thow\tdepth\tcm2\trows_fwd\trows_rev\tt\n" + "".join("\t".join(r) + "\n" for r in R)); print("; ".join("%s %s %d sheets, %.0f cm2" % (*k, cnt[k], tot[k]) for k in sorted(tot)))
