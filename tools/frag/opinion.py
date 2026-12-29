"""opinion.py KEPT ZA ZB SEGDIR...: a second opinion on sheets from windows the solve has not seen (another grid; KEPT: uw keep's zarr, unpacked by uw unkeep to KEPT.t if not there).
Pairs of points of one sheet D grid points apart (D 8, 20: 40 and 100 voxels) along rows and columns, both inside one window (8 voxels from its rim), both on a band over .5 there: the window's phase step
between them should be 0. Printed: the share of pairs with a step over half a turn (`apart`: the window says these are different layers), its mean over sheets by area, and the share within .15.
A window has its own errors (it counts layers wrongly in places), so the level is not zero for perfect sheets; the same windows judge every set. Pairs along filled points are left out."""
import sys, os, glob, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import measure as M
kept, za, zb = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); d = kept.rstrip("/") + ".t"; H = 96; T = np.array(sorted(list(map(int, l.split())) for f in glob.glob(d + "/tiles-z*.tsv") for l in open(f) if l[0] != "#"))
ST = [M.load(s, za, zb) for s in sys.argv[4:]]; PR = []
for S in ST:
    out = []
    for D in (8, 20):
        A, B, I = [], [], []
        for i, (n, X, Y, Z, v, f) in enumerate(S):
            P = np.stack([Z, Y, X], -1); g = v & (f == 90)
            for a, b in (((slice(None, -D), slice(None)), (slice(D, None), slice(None))), ((slice(None), slice(None, -D)), (slice(None), slice(D, None)))): m = g[a] & g[b]; m[::1] &= (np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1])) % 3) == 0; A.append(P[a][m]); B.append(P[b][m]); I.append(np.full(m.sum(), i, np.int32))
        A, B, I = map(np.concatenate, (A, B, I)); o = np.argsort(A[:, 0], kind='stable'); A, B, I = A[o], B[o], I[o]; out.append((D, A, B, I, np.zeros(len(A), np.int32), np.zeros(len(A), np.int32), np.zeros(len(A), np.int32)))
    PR.append(out)
for t in T:
    o = t[4:7]
    if o[0] >= zb or o[0] + 192 <= za: continue
    b = None
    for out in PR:
        for D, A, B, I, n, bad, good in out:
            u0, u1 = np.searchsorted(A[:, 0], (o[0] + 8, o[0] + 184)); a_, b_ = A[u0:u1], B[u0:u1]; k = np.flatnonzero((a_[:, 2] >= o[2] + 8) & (a_[:, 2] < o[2] + 184)); k = k[((a_[k] >= o + 8) & (a_[k] < o + 184) & (b_[k] >= o + 8) & (b_[k] < o + 184)).all(1)] + u0
            if not len(k): continue
            if b is None: b = np.fromfile(f"{d}/t{t[0]:07d}.bin", np.uint8); ph = b[:2 * H ** 3].view(np.int16).reshape(H, H, H) / 2048.; bd = b[2 * H ** 3:3 * H ** 3].reshape(H, H, H)
            p, q = (tuple(np.clip(np.rint((x[k] - o) / 2 - .25).astype(int), 0, H - 1).T) for x in (A, B)); ok = (bd[p] > 127) & (bd[q] > 127); s = np.abs(ph[p] - ph[q]); n[k] += ok; bad[k] += ok & (s > .5); good[k] += ok & (s < .15)
for s, S, out in zip(sys.argv[4:], ST, PR):
    for D, A, B, I, n, bad, good in out:
        m = n > 0; w = np.bincount(I[m], minlength=len(S)); r = np.bincount(I[m], bad[m] / n[m], minlength=len(S)); print(s, f"{5 * D} voxels: {m.sum()} pairs ({m.mean():.2f} of all seen), apart {100 * (bad[m] / n[m]).mean():.2f} %, within .15 {100 * (good[m] / n[m]).mean():.1f} %; worst", [(S[i][0], round(100 * r[i] / w[i], 1)) for i in np.argsort(-r / np.maximum(w, 1))[:5]])
        q = (A[m][:, 0] // 512).astype(int); print("   by 512 voxels of z, pairs and apart %:", " ".join(f"{c}:{100 * e / max(c, 1):.2f}" for c, e in zip(np.bincount(q), np.bincount(q, bad[m] / n[m]))))
        np.savez(f"/root/op-{os.path.basename(s.rstrip('/'))}-{D}.npz", A=A[bad > 0], B=B[bad > 0], I=I[bad > 0], names=[x[0] for x in S])
