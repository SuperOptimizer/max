"""wallfib.py OUT LAY.npz SECTORS.npz [EACH]: what the fibres say about the walls of sectors.py's list (docs/wsm.md, "Fibres across a wall"). OUT: the strip with its fibres along it (fibrun.py's ground: known, slant read). Where a met link along the sheet crosses wall i, one tile (fibrun.py: 4.8 mm high, 3 mm long) on each side of it; the likeness of the two profiles across the fibres as the numbers have it, and as they would be if the sector moved by its turn (the tile on the moving side taken from the sheet that would come to lie there). At most EACH (3000) places a wall, one for each 3 mm of wall and turn. Beside it the same at places inside the moving region: a wall that is right looks like those.
Prints: places, likeness now and moved, how often now wins, z (mean difference over its error, turns as lots); the same inside"""
import sys, numpy as np
AV = sys.argv; E_ = int(AV[4]) if len(AV) > 4 else 3000; SEC = AV[3]; sys.argv = AV[:3] + ["1"]
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fibrun as F
from multiprocessing import Pool
from scipy.spatial import cKDTree
Z, S = F.Z, np.load(SEC); lf = F.lf; mv = np.unpackbits(S["move"], axis=1, count=int(S["a"].max() if not len(S["move"]) else max(S["a"].max(), S["b"].max(), S["node"].max())) + 1) > 0 if len(S["move"]) else []; nd = S["node"][Z["node"]]; U = (Z["U"] - [F.u0, F.v0]) / F.Q; a, b = Z["a"], Z["b"]; g = lf[a] & lf[b]; a, b = a[g], b[g]
_, near = cKDTree(U[lf]).query(np.stack([F.px_, F.py], 1) * F.ST + F.ST // 2, workers=16); ndp = nd[lf][near]   # each grid place's node
GAP = 6   # pixels from the wall to the tile's near side: the two tiles 3.9 mm apart by their middles
def one(q):
    i, v, u, s, d = q; r = []; v = int(v) - F.H // 2   # u: the wall; s: +1, the moving side has the larger u
    um, uo = (u + s * (GAP + F.W / 2) - F.W / 2 for s in (s, -s)); um, uo = int(um), int(uo); m = int(.15 / F.px + (2 * GAP + F.W) * np.tan(np.radians(3))); A = lambda v, u: F.A[max(v, 0) // 32, max(u, 0) // 32]
    if min(v, um, uo) < 0: return None
    p = F.prof(v, uo, A(v, uo), 0); c = (v + F.H // 2) // F.ST, (um + F.W // 2) // F.ST
    if p is None or c[0] >= F.IX.shape[0] or c[1] >= F.IX.shape[1] or F.IX[c] < 0: return None
    k = F.IX[c]; M = MV[ndp[k]]; k0 = F.IX[c[0], min((uo + F.W // 2) // F.ST, F.IX.shape[1] - 1)]
    if k0 < 0 or M != INS[0] and not INS[1] or (MV[ndp[k0]] and not INS[1]): return None
    q0 = F.prof(v, um, A(v, um), m); dd, t = F.TR[0].query(np.r_[F.P[k], (F.T[k] - d) * 200.])
    if q0 is None or dd > 60 or abs(F.T[t] - F.T[k] + d) > .1 or not MV[ndp[t]]: return None
    vv, uu = F.py[t] * F.ST - F.H // 2, F.px_[t] * F.ST - F.W // 2; q1 = F.prof(vv, uu, A(vv, uu), m) if vv >= 0 and uu >= 0 else None
    return None if q1 is None else (F.like(p, q0, m), F.like(p, q1, m), F.T[k])
def show(R, n):
    R = np.array([r for r in R if r]); 
    if len(R) < 20: return f"{len(R)} places of {n}: too few"
    d = R[:, 0] - R[:, 1]; t = np.floor(R[:, 2]); u, j = np.unique(t, return_inverse=True); s = np.bincount(j, d); err = np.sqrt((s ** 2).sum()) / len(d); return f"{len(R)} of {n} places on {len(u)} turns: now {R[:, 0].mean():.3f}, moved {R[:, 1].mean():.3f}, now wins {np.mean(d > 0):.3f}, z {d.mean() / max(err, 1e-9):+.1f}"
if __name__ == "__main__":
    rng = np.random.default_rng(3)
    for i in range(len(mv)):
        MV = mv[i]; ma, mb = MV[nd[a]], MV[nd[b]]; e = np.nonzero(ma != mb)[0]; du, dv = U[b[e], 0] - U[a[e], 0], U[b[e], 1] - U[a[e], 1]; ok = abs(du) > abs(dv); e, du = e[ok], du[ok]; s = np.sign(du) * np.where(mb[e], 1, -1); v, u = (U[a[e], 1] + U[b[e], 1]) / 2, (U[a[e], 0] + U[b[e], 0]) / 2; _, f = np.unique(np.stack([v // 40, u // 400], 1), axis=0, return_index=True); f = rng.permutation(f); n = len(f); f = f[:E_]
        d = int(S["dir"][i]) if "dir" in S else 1; INS = (True, False)
        with Pool(32) as p: R = p.map(one, [(i, v[j], u[j], s[j], d) for j in f], 20)
        h = np.nonzero(MV[ndp])[0]; h = rng.choice(h, min(E_, len(h)), False) if len(h) else h; INS = (True, True)
        with Pool(32) as p: R2 = p.map(one, [(i, F.py[j] * F.ST, F.px_[j] * F.ST, 1, d) for j in h], 20)
        print(f"wall {i} (sure {S['sure'][i]:.2f}): {show(R, n)} | inside: {show(R2, len(h))}", flush=True)
