"""wsmtilescore.py TRUTH.npz DIR...: single tiles of any side against the exact turns, before any sync (what the net itself gets right). Pairs of papyrus voxels of one tile .5 mm
apart on different sheets, right when the phase's difference is the turn difference to within half a turn, by the tile's best sign (box voxels are 9.6 um). `turns`: the phase's
change over the truth's. By depth: the pair's nearer distance to the tile's face, in voxels: < 16, 16-32, 32-64, 64 and more, so that sides compare at the same depth."""
import sys, os, numpy as np
T = np.load(sys.argv[1]); W, M = T["W"], T["m"] & np.isfinite(T["W"]); D = .5 * 1000 / 9.596 / 2
for d in sys.argv[2:]:
    og = {}; H = 0
    for f in os.listdir(d):
        if f.endswith(".tsv"):
            for l in open(f"{d}/{f}"):
                if l[0] == "#": H = int(l.split("(side ")[1].split(",")[0]) // 2
                else: v = l.split(); og[int(v[0])] = [int(q) // 2 for q in v[4:7]]
    A = []; tr = []; rng = np.random.default_rng(1)
    for i, (z, y, x) in sorted(og.items()):
        s = np.s_[z:z + H, y:y + H, x:x + H]; w, m = W[s], M[s]
        if m.mean() < .2: continue
        p = np.fromfile(f"{d}/t{i:07d}.bin", np.int16, H ** 3).reshape(H, H, H) / 2048.; a = rng.integers(0, H, (120000, 3)); a = a[m[tuple(a.T)]]; v = rng.normal(size=a.shape)
        b = np.rint(a + v * (D / np.linalg.norm(v, axis=1, keepdims=True))).astype(int); k = ((b >= 0) & (b < H)).all(1); a, b = a[k], b[k]
        dw = w[tuple(a.T)] - w[tuple(b.T)]; k = m[tuple(b.T)] & (np.abs(dw) >= .5); a, b, dw = a[k], b[k], dw[k]; du = p[tuple(a.T)] - p[tuple(b.T)]; g = 1 if (du * dw).sum() > 0 else -1
        e = 2 * np.minimum(np.minimum(a, H - 1 - a).min(1), np.minimum(b, H - 1 - b).min(1)); A.append(np.stack([np.abs(g * du - dw) < .5, e], 1)); tr.append((g * du * np.sign(dw)).sum() / np.abs(dw).sum())
    A = np.concatenate(A); B = [(0, 16), (16, 32), (32, 64), (64, 999)]; c = [A[(A[:, 1] >= l) & (A[:, 1] < h), 0] for l, h in B]
    print(f"{os.path.basename(d):12s} side {2 * H} {len(tr):4d} tiles: right at .5 mm {A[:, 0].mean():.4f}, turns {np.mean(tr):.3f}; by depth " + "  ".join(f"{q.mean():.4f}" if len(q) > 500 else "   -  " for q in c))
