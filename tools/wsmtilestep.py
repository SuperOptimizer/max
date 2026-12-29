"""wsmtilestep.py FIBRES.npz Z Y X DIR...: inside single tiles, before any sync (no seams): the phase's mean change across the sheets (turns a voxel) at the traced fibres' points,
all, and by depth from the tile's face in voxels (< 16, 16-32, 32-64, 64 and more); and the share of points 50 and 100 voxels apart on one fibre over half a turn apart.
Box origin in level-2 voxels. A side that loses turns has a lower step at the same points."""
import sys, os, numpy as np
Z = np.load(sys.argv[1]); o = np.array(list(map(int, sys.argv[2:5]))); q = np.rint((Z["pts"] - o) / 2 - .25).astype(int); cid = np.repeat(np.arange(len(Z["off"]) - 1), np.diff(Z["off"]))
for d in sys.argv[5:]:
    og = []; H = 0
    for f in os.listdir(d):
        if f.endswith(".tsv"):
            for l in open(f"{d}/{f}"):
                if l[0] == "#": H = int(l.split("(side ")[1].split(",")[0]) // 2
                else: v = l.split(); og.append((int(v[0]), np.array([int(c) // 2 for c in v[4:7]])))
    S = []; X = []; bad = {25: [0, 0], 50: [0, 0]}
    for i, t in og:
        p = np.fromfile(f"{d}/t{i:07d}.bin", np.int16, H ** 3).reshape(H, H, H) / 2048.; a = q - t; k = ((a > 0) & (a < H - 1)).all(1); c = a[k]
        S.append(np.sqrt(sum(((p[tuple((c + e).T)] - p[tuple((c - e).T)]) / 4) ** 2 for e in np.eye(3, dtype=int)))); X.append(2 * np.minimum(c, H - 1 - c).min(1))
        v = np.full(len(q), np.nan); v[k] = p[tuple(c.T)]
        for n in bad: g = np.abs(v[n:] - v[:-n])[cid[n:] == cid[:-n]]; g = g[np.isfinite(g)]; bad[n][0] += (g > .5).sum(); bad[n][1] += len(g)
    S, X = np.concatenate(S), np.concatenate(X)
    print(f"{os.path.basename(d):12s} side {2 * H}: step {S.mean():.5f}  by depth " + " ".join(f"{S[(X >= a) & (X < b)].mean():.5f}" for a, b in ((0, 16), (16, 32), (32, 64), (64, 999)) if ((X >= a) & (X < b)).any()) + "  over half a turn at 50, 100: " + " ".join(f"{b[0] / b[1]:.4f}" for b in bad.values()), flush=True)
