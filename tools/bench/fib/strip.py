"""strip.py: PHerc0358's laid strip as a judge: load(THIN, the scroll's centre line), then sheets(points, their angles, a0, base): the strip's sheet each point lies on. THIN: .npz, or the packed crop (.xz with its .json). UM: the scan's voxel in micrometres; COLS: the columns used (both from the environment)"""
import json, os, numpy as np
from scipy.spatial import cKDTree
VX = float(os.environ.get("UM", 9.362)) / 1000; MM = 1 / VX; TAU = 2 * np.pi; wrap = lambda a: a - np.rint(a)
def unpack(f):   # rows, columns, places as neighbours' differences, turns to .001
    import lzma; b = np.frombuffer(lzma.decompress(open(f, "rb").read()), "u1"); n = json.load(open(f[:-3] + ".json"))["n"]; q = [np.cumsum(b[4 * n * i:4 * n * (i + 1)].reshape(4, -1).T.copy().view("<i4")[:, 0], dtype="i4") for i in range(6)]; q[2:5] = [np.cumsum(v, dtype="i4") for v in q[2:5]]; e = 24 * n + (n + 7) // 8
    return dict(row=q[0], column=q[1], zyx_quarter_voxels=np.stack(q[2:5], 1), turn=(q[5] / 1000).astype("f4"), two=np.unpackbits(b[24 * n:e])[:n].astype(bool), grade=b[e:e + n])
def ang(p): p = np.atleast_2d(p); return np.arctan2(p[:, 1] - np.interp(p[:, 0], U[:, 0], U[:, 1]), p[:, 2] - np.interp(p[:, 0], U[:, 0], U[:, 2])) / TAU
LO, HI = (int(v) for v in os.environ.get("COLS", "4700,127000").split(","))
def load(SF, centre, lo=LO, hi=HI):   # (columns outside lo .. hi are left out: the core, and the outer end where the first strip does not fit)
    global U, X, T, GR, th, I, NO, tree, ro, co
    U = np.array(centre); Z = unpack(SF) if SF.endswith(".xz") else np.load(SF); keep = ~Z["two"] & (Z["column"] >= lo) & (Z["column"] < hi); ro, co = (Z[k][keep].astype("i4") // 4 for k in ("row", "column")); X = (Z["zyx_quarter_voxels"][keep] / 4).astype("f4"); T = Z["turn"][keep]; GR = Z["grade"][keep]
    th = ang(X).astype("f4"); I = np.full((ro.max() + 3, co.max() + 3), -1, "i4"); I[ro, co] = np.arange(len(ro))
    def diff(a, b):   # from the node before to the node after, or to the node itself where one is missing
        i, j = I[ro + a, co + b], I[ro - a, co - b]; me = np.arange(len(ro)); far = lambda k: (k < 0) | (np.abs(X[k] - X).max(1) > 60); i, j = np.where(far(i), me, i), np.where(far(j), me, j); return X[i] - X[j]
    NO = np.cross(diff(1, 0), diff(0, 1)); L = np.linalg.norm(NO, axis=1); ok = L > 1; NO[ok] /= L[ok][:, None]; NO[~ok] = np.nan; tree = cKDTree(X)
def sheets(Q, u, a0, base):   # the strip's sheet at points Q (angle u, unwrapped from a0), counted from number `base`; nan: none near enough
    if not len(Q): return np.zeros(0)
    near = tree.query(Q, k=32, distance_upper_bound=45, workers=4)[1]; bad = near >= len(X); near = np.where(bad, 0, near); D = Q[:, None] - X[near]; h = (D * NO[near]).sum(2); lat = np.sqrt(np.maximum((D ** 2).sum(2) - h ** 2, 0)); s = np.rint(T[near] + a0 + wrap(th[near] - a0) + 0 * h - base); s = s + np.rint(u - a0 - wrap(u - a0))[:, None]
    bad |= ~np.isfinite(h) | (lat > 30); o = np.full(len(Q), np.nan); a, b = np.nonzero(~bad)
    if not len(a): return o
    v, hh = s[a, b], h[a, b]; k = np.lexsort((lat[a, b], v, a)); a, v, hh = a[k], v[k], hh[k]; f = np.r_[True, (a[1:] != a[:-1]) | (v[1:] != v[:-1])]; a, v, hh = a[f], v[f], hh[f]   # of every sheet the node least to the side
    k = np.lexsort((np.abs(hh), a)); f = k[np.r_[True, a[k][1:] != a[k][:-1]]]; me = np.full(len(Q), np.nan); me[a[f]] = hh[f]; o[a[f]] = v[f]; q = np.full(len(Q), np.inf); ot = np.ones(len(a), bool); ot[f] = False; np.minimum.at(q, a[ot], np.abs(hh[ot] - me[a[ot]])); q[~np.isfinite(q)] = 15.; o[~(np.abs(me) < .35 * np.clip(q, 8, 25))] = np.nan
    return o
def base_at(q, a0, r=25):   # the number of the sheet that points q lie on, counted as sheets() counts
    d, i = tree.query(q); g = d < r; return np.median(T[i[g]] + a0 + wrap(th[i[g]] - a0)) if g.any() else np.nan
