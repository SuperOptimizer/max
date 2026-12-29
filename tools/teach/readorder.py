"""readorder.py SHEETS MAPS OUT.tsv: which layer order each sheet of a flattened roll reads in, by the three nets, against its depth in the stack. For every sheet: its place across the stack (0 one side, 1 the other: the mean over columns of 256 voxels of its rank between the
outermost sheets, along the axis the normals point), cm2, and per net the log ratio of the share over a cutoff in the forward order to that in reverse (the cutoff: the net's own 98th percentile over all sheets and both orders). OUT: sheet, depth, cm2, f/r of v3, v4, st, votes. The decision is
written by hand rules in docs/labels.md, not here."""
import glob, os, sys
import numpy as np, tifffile
S, M, O = sys.argv[1:4]; P = {}
for d in sorted(glob.glob(S + "/*/x.tif")):
    d = os.path.dirname(d); a = np.stack([tifffile.imread(f"{d}/{c}.tif")[::8, ::8] for c in "zyx"], -1).astype(float); P[os.path.basename(d)] = a[(a >= 0).all(-1)]
C, D = {}, {}
for k, p in P.items():
    q, i = np.unique((p[:, [0, 2]] // 256).astype(int), axis=0, return_inverse=True); i = i.ravel(); m = np.bincount(i, p[:, 1]) / np.bincount(i)
    for u, y, n in zip(map(tuple, q), m, np.bincount(i)): C.setdefault(u, []).append((y, k, n))
for L in C.values():
    y = np.array([l[0] for l in L]); r = max(y.max() - y.min(), 1)
    if len(L) > 3:
        for l in L: D.setdefault(l[1], []).append(((l[0] - y.min()) / r, l[2], l[0]))
F = {os.path.basename(f)[:-4]: f for f in glob.glob(M + "/*.npz") if ".tmp" not in f and not f.endswith(".part")}; N = ("v3", "v4", "st"); H = {}
for k, f in F.items():
    q = np.load(f)
    for n in N: H[k, n] = [np.bincount(q[n + s].ravel(), minlength=256)[1:] for s in ("", "r")]
T = {}
for n in N: h = sum(sum(H[k, n]) for k in F); T[n] = int(np.searchsorted(np.cumsum(h), .98 * h.sum()))
print("cutoffs", {n: round(t / 254, 2) for n, t in T.items()}); R = []
for k in F:
    w = D.get(k, [(np.nan, 1, np.nan)]); w = np.array(w); dp = np.average(w[:, 0], weights=w[:, 1]); y = np.average(w[:, 2], weights=w[:, 1]); a = H[k, "v3"][0].sum() * (9.362e-4) ** 2; s = [[h[T[n]:].sum() / max(h.sum(), 1) for h in H[k, n]] for n in N]; R.append((k, dp, y, a, *[np.log2((u + 2e-4) / (v + 2e-4)) for u, v in s], *[max(u, v) for u, v in s]))
R.sort(key=lambda r: r[1]); open(O, "w", newline="\n").write("sheet\tdepth\ty\tcm2\tlr_v3\tlr_v4\tlr_st\ttop_v3\ttop_v4\ttop_st\n" + "".join(r[0] + "".join("\t%.4f" % v for v in r[1:]) + "\n" for r in R))
for r in R: print(r[0], "depth %.2f y %.0f %5.1f cm2 | log2 fwd/rev %5.1f %5.1f %5.1f | top %.3f %.3f %.3f" % r[1:])
