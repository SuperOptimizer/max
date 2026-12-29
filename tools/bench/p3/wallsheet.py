"""wallsheet.py MAP WALLS.npz PUBDIR OUT [NP 16]: at each wall place of wallvote.py, does our strip stay on the published sheet it comes from? By distance alone, no turn numbers: a sheet S (paris3-*, mesh in full voxels) that our strip lies on (within 1.5 cells along S's normal, at 1.5 to 3 mm from the wall on one side) and that runs on over there: how far off S the strip lies at 1.5 to 3 mm on the other side. Under 2.5 cells: stays (0). 4.5 to 9.5: steps to the next sheet (+1 along S's normal turned outward, -1 against it). Else 9; no sheet: -9.
OUT-wallsheet.npz: t (truth seen from the left / lower side), S (which sheet), dl, dr (median distance on either side), names"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; MP, WL, PUB, OUT = sys.argv[1:5]; NP = int(sys.argv[5]) if len(sys.argv) > 5 else 16
h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(MP + ".txt").read().split())]; X = np.memmap(MP + ".xyz.f4", "f4", "r", shape=(h, w, 3)); R = np.load(WL)["R"]; OF = np.r_[-40:-19:4, 20:41:4]; ax = R[:, 4].astype(int); u, v = R[:, 17].astype(int), R[:, 18].astype(int)
U = np.clip(u[:, None] + np.where(ax[:, None] == 0, OF, 0), 0, w - 1); V = np.clip(v[:, None] + np.where(ax[:, None] == 1, OF, 0), 0, h - 1); o = np.argsort(U.ravel()); G = np.empty((U.size, 3), "f4"); G[o] = X[V.ravel()[o], U.ravel()[o]]; G = G.reshape(U.shape + (3,))
def sheet(q):   # -> places, signed distance along S's normal at the 12 points, nan where S does not run
    P = np.stack([np.asarray(Image.open(f"{PUB}/{q}.{a}.tif"), "f8") for a in "zyx"], 2); ok = (P > 0).all(2); P = (P + .5) / 8 - .5; P[~ok] = np.nan; n = np.zeros(P.shape); n[1:-1, 1:-1] = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1]); l = np.linalg.norm(n, axis=2); g = ok & np.isfinite(l) & (l > 1e-6); p, n = P[g], n[g] / l[g][:, None]
    if len(p) < 500: return None
    lo, hi = p.min(0) - 12, p.max(0) + 12; i = np.nonzero(((G[:, 5] > lo) & (G[:, 5] < hi)).all(1) | ((G[:, 6] > lo) & (G[:, 6] < hi)).all(1))[0]
    if not len(i): return None
    x = np.nan_to_num(G[i].astype("f8"), nan=-1e6); T = cKDTree(p); d, j = T.query(x.reshape(-1, 3), distance_upper_bound=14); f = np.isfinite(d); j = np.where(f, j, 0); e = x.reshape(-1, 3) - p[j]; s = (e * n[j]).sum(1); lat = np.sqrt(np.maximum((e * e).sum(1) - s * s, 0)); s = np.where(f & (lat < 3), s, np.nan).reshape(len(i), -1); r = np.isfinite(s); k = (r[:, :6].sum(1) >= 5) & (r[:, 6:].sum(1) >= 5)
    if not k.any(): return None
    return i[k], np.nanmedian(s[k, :6], 1), np.nanmedian(s[k, 6:], 1)
if __name__ == "__main__":
    N = sorted(f[:-6] for f in os.listdir(PUB) if f.endswith(".x.tif"))
    with Pool(NP) as p: r = p.map(sheet, N, 1)
    t = np.full(len(R), -9); S = np.full(len(R), -1); dl, dr = np.full(len(R), np.nan), np.full(len(R), np.nan); best = np.full(len(R), 9.)
    for k, q in enumerate(r):
        if q is None: continue
        i, a, b = q; m = np.minimum(abs(a), abs(b)); y = (m < 1.5) & (m < best[i]); i, a, b = i[y], a[y], b[y]; best[i] = m[y]; S[i] = k; dl[i], dr[i] = a, b; far = np.where(abs(a) <= abs(b), b, a); t[i] = np.where(abs(far) < 2.5, 0, np.where((abs(far) >= 4.5) & (abs(far) <= 9.5), np.sign(far), 9))
    np.savez_compressed(OUT + "-wallsheet.npz", t=t, S=S, dl=dl, dr=dr, names=np.array(N)); y = t > -9; print(f"{len(R)} wall places, {y.sum()} on a published sheet that runs on over the wall ({len(np.unique(S[y]))} sheets): stays {np.mean(t[y] == 0):.3f}, steps to the next sheet {np.mean(abs(t[y]) == 1):.3f}, neither {np.mean(t[y] == 9):.3f}")
