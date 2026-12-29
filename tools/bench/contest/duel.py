"""duel.py A B: two unwraps A and B of one scroll and scan (prefixes: .txt .xyz.f4 .ct.u8 .g.u8 -slant.npz; A-steps0.npz of fibstep.py for the noise): where a step of 3.6 mm from one and the same place leads to two different sheets, with which of the two do the papyrus fibres side? Neither strip's count of turns is asked, so a strip that leaves sheets out gains nothing by it (fibstep.py cannot see a slip onto a sheet that the strip does not have).
From every place of A's lattice (fibstep.py's) that lies on B too (within 1.5 cells of its sheet): A's place one step on, along or up, and the place of B, within 40 pixels round B's own step, that comes nearest to it. Under 2 cells off B's sheet there: the two agree. From 3.5 to 40 cells: they part, and the likeness of the fibres of the first place to those of A's and of B's next place is compared (LA - LB). Shares fitted as in fibstep.py: A wrong, B wrong, error by lots of 10 cm of strip."""
import sys, os, numpy as np
AV = sys.argv; HERE = os.path.dirname(os.path.abspath(__file__)); P3 = next(p for p in (os.path.join(HERE, "../p3"), "/root/max/tools/bench/p3") if os.path.exists(os.path.join(p, "fibstep.py")))
from multiprocessing import Pool
from scipy.spatial import cKDTree
SRC = open(os.path.join(P3, "fibstep.py")).read().split('if __name__ == "__main__"')[0].replace("from multiprocessing import Pool\n", "")
class M: pass
def load(o):
    m = M(); sys.argv = ["x", o, "x", "1"]; m.__dict__["g"] = g = {"__file__": os.path.join(P3, "fibstep.py")}; exec(SRC, g); m.h, m.w, m.X, m.G = g["h"], g["w"], g["X"], g["G"]
    S = np.load(o + "-slant.npz"); a = np.zeros((m.h // 32 + 3, m.w // 32 + 3), "f4"); k = (S["at"] < (m.h, m.w)).all(1); a[S["at"][k, 0] // 32, S["at"][k, 1] // 32] = np.where(S["sure"][k] > 6, S["slant"][k], 0); m.A = a; ST = 8
    P = np.asarray(m.X[ST // 2::ST, ST // 2::ST]); k = np.isfinite(P[..., 0]) & (np.asarray(m.G[ST // 2::ST, ST // 2::ST]) >= 1); m.py, m.px = np.nonzero(k); m.P = P[k]; m.g["A"] = a; return m
A, B = load(AV[1]), load(AV[2]); g = A.g; PI, M_, like, H = g["PI"], g["M_"], g["like"], g["H"]; ST = 8; TB = cKDTree(B.P)
def near(P, v, u, r):   # B's pixel nearest to P within r pixels of (v, u); how far P is off B's sheet there
    a, b = max(int(v) - r, 0), max(int(u) - r, 0); q = np.asarray(B.X[a:int(v) + r + 1, b:int(u) + r + 1]); d = np.linalg.norm(q - P, axis=2)
    if not d.size or not np.isfinite(d).any(): return 1e9, 0, 0
    i, j = np.unravel_index(np.nanargmin(d), d.shape); i, j = a + i, b + j
    if not (2 <= i < B.h - 2 and 2 <= j < B.w - 2): return 1e9, 0, 0
    n = np.cross(np.asarray(B.X[i + 2, j]) - np.asarray(B.X[i - 2, j]), np.asarray(B.X[i, j + 2]) - np.asarray(B.X[i, j - 2])); l = np.linalg.norm(n); e = P - np.asarray(B.X[i, j])
    if not l > 0: return 1e9, 0, 0
    f = abs(float(e @ n)) / l; s = np.sqrt(max(float(e @ e) - f * f, 0)); return (f if s < 6 else 1e9), i, j   # a pixel is 4 cells wide
def row(j):
    o = []; u = PI // 2 + j * PI
    for i in range((A.h - PI) // PI + 1):
        v = PI // 2 + i * PI
        if v >= A.h or u >= A.w or A.G[v, u] < 1 or not np.isfinite(A.X[v, u, 0]): continue
        p0 = np.asarray(A.X[v, u]); d, n = TB.query(p0)
        if d > 12: continue
        d, bv, bu = near(p0, B.py[n] * ST + 4, B.px[n] * ST + 4, 12)
        if d > 1.5: continue
        for ax, (v2, u2) in enumerate(((v, u + PI), (v + PI, u))):
            if v2 >= A.h or u2 >= A.w or A.G[v2, u2] < 1: continue
            p1 = np.asarray(A.X[v2, u2])
            if not np.isfinite(p1[0]): continue
            d, cv, cu = near(p1, bv + (v2 - v), bu + (u2 - u), 40)
            if d > 40 or B.G[cv, cu] < 1: o.append([ax, i, j, d, np.nan, np.nan, A.G[v2, u2], 0]); continue
            if d < 3.5: o.append([ax, i, j, d, np.nan, np.nan, A.G[v2, u2], B.G[cv, cu]]); continue
            p = A.g["prof"](ax, v, u, A.A[v // 32, u // 32], 0); q = A.g["prof"](ax, v2, u2, A.A[v2 // 32, u2 // 32], M_); r = B.g["prof"](ax, cv, cu, B.A[cv // 32, cu // 32], M_)
            o.append([ax, i, j, d, np.nan if p is None or q is None else like(p, q), np.nan if p is None or r is None else like(p, r), A.G[v2, u2], B.G[cv, cu]])
    return o
if __name__ == "__main__":
    with Pool(int(os.environ.get("NP", 24))) as p: R = np.array([q for r in p.imap(row, range((A.w - PI) // PI), 20) for q in r])
    R0 = np.load(AV[1] + "-steps0.npz")["R"].astype("f8"); n2 = np.concatenate([R0[:, 7] - R0[:, 9], R0[:, 8] - R0[:, 10]]); n2 = n2[np.isfinite(n2)]; TAU = np.r_[n2, -n2]; both = R[:, 7] >= 1; print(f"{len(R)} steps from places both have; {np.mean(R[both, 3] < 2):.3f} lead both to one place, {np.mean((R[both, 3] >= 3.5) & (R[both, 3] < 40)):.4f} to two sheets; no ground of B there {1 - both.mean():.3f}")
    F = both & (R[:, 3] >= 3.5) & np.isfinite(R[:, 4]) & np.isfinite(R[:, 5]); rng = np.random.default_rng(0); fit = g["fit"]
    for nm, k in (("all", F), ("along the strip", F & (R[:, 0] == 0)), ("up the strip", F & (R[:, 0] == 1)), ("3.5 to 11 cells apart", F & (R[:, 3] < 11)), ("11 and more", F & (R[:, 3] >= 11)), ("both known well (likely, trusted)", F & (R[:, 6] >= 2) & (R[:, 7] >= 2)), ("bridged in one", F & ((R[:, 6] < 2) | (R[:, 7] < 2)))):
        if k.sum() < 150: print(nm, k.sum(), "steps: too few"); continue
        z = R[k, 4] - R[k, 5]; a, b = fit(z, TAU)[0], fit(-z, TAU)[0]; c = np.unique(R[k, 2] // 28, return_inverse=True)[1]; v = []
        for _ in range(20): q = np.concatenate([np.nonzero(c == t)[0] for t in rng.integers(0, c.max() + 1, c.max() + 1)]); v.append((fit(z[q], TAU, 150)[0], fit(-z[q], TAU, 150)[0]))
        e = np.std(v, 0); print(f"{nm}: {k.sum()} steps part; A's next place is the liker one on {np.mean(z > 0):.3f} (mean {z.mean():+.4f} +- {z.std() / np.sqrt(len(z)):.4f}); wrong: A {a:.2f} +- {e[0]:.2f}, B {b:.2f} +- {e[1]:.2f}")
    np.save(AV[1] + "-duel.npy", R.astype("f4"))
