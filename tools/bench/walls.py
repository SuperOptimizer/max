"""walls.py BOX,BOX... ARM...: walls of the count on papyrus (cells of 2 voxels, the scan's mean 85 and over, a number in every arm): cm2 of faces between neighbouring cells whose count (f-ARM.npz) steps by over half a turn, a cm3 of papyrus; those where the phase itself hardly steps (under .08 turn a cell: the sheet itself is cut, not two sheets parted); steps of 1.5 and more. Errors: blocks of 64 cells, against the first arm (docs/wsm.md, "Walls and lines")"""
import sys, numpy as np
A = sys.argv[2:]; W = {a: [] for a in A}; V = []; big, ins = dict.fromkeys(A, 0), dict.fromkeys(A, 0); c = 2 * 9.362e-4; sl = lambda a, u, v: tuple(slice(u, v) if k == a else slice(None) for k in range(3))
for D in sys.argv[1].split(","):
    q = [np.load(f"{D}/f-{a}.npz") for a in A]; h = q[0]["num"].shape; ct = np.memmap(D + "/ct.u8", "u1", "r", shape=tuple(2 * v for v in h)); P = np.stack([ct[2 * z:2 * z + 2].reshape(2, h[1], 2, h[2], 2).mean((0, 2, 4)) for z in range(h[0])]) >= 85
    for z in q: P &= z["num"] > -32768
    g = [np.arange(v) // 64 for v in h]; K = (g[0][:, None, None] * 100 + g[1][None, :, None] * 10 + g[2][None, None]).astype("i4") if max(h) < 640 else (g[0][:, None, None] * 10000 + g[1][None, :, None] * 100 + g[2][None, None]).astype("i4"); m = K.max() + 1; V.append(np.bincount(K[P], None, m))
    for a, z in zip(A, q):
        F = z["num"].astype("i4") * 254 + z["phi"]; w = np.zeros(m)
        for ax in range(3): e = np.diff(F, axis=ax); d = abs(e); x = (d > 127) & P[sl(ax, 0, -1)] & P[sl(ax, 1, None)]; ins[a] += int((x & (abs(e - 254 * np.rint(e / 254)) < 20)).sum()); w += np.bincount(K[sl(ax, 0, -1)][x], None, m); big[a] += int((d[x] > 381).sum())
        W[a].append(w)
V = np.concatenate(V); k = V > 1000; V = V[k]; W = {a: np.concatenate(W[a])[k] for a in A}; G = np.random.default_rng(3).integers(0, len(V), (400, len(V)))
for a in A:
    d = W[a] - W[A[0]]; print(f"  {a}: walls {W[a].sum() / V.sum() / c:.3f} cm2 a cm3 ({d.sum() / V.sum() / c:+.3f} +- {np.std(d[G].sum(1) / V[G].sum(1)) / c:.3f}), within a sheet {ins[a] / V.sum() / c:.3f}, over one turn {big[a] / V.sum() / c:.3f}")
