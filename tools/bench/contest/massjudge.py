"""massjudge.py J RAW COUNT.n ..: counts of the same slabs judged by the scan, before anything is laid; no link and no vote asked. From patches drawn by lot go outwards along the patch's normal to the nearest patch with the next turn's number (at most 1.2 mm on): how much papyrus lies between their middles, in sheets? One is right; 1.5 and more: a sheet is missing between two turns; under a half: one sheet counted twice. After an earlier judge of a laid strip (grey over 45 times um; one sheet = the median where the two are 70 to 130 um apart with no air between, all over 80; taken from the first count and kept for all).
Then the nearest patch outwards, whatever its number: do the turns the count gives and the papyrus between the two, in whole sheets, agree? RAW: level-1 chunks z_y_x of 128^3 (rawup.py). Z0 Z1: only patches of these heights (voxels). N: how many (200000)"""
import sys, os, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV, sys.argv = sys.argv, sys.argv[:1]
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
D, RAW = AV[1:3]; UM = float(os.environ.get("UM", 9.362)); N = int(os.environ.get("N", 200000)); Z = np.load(AV[3][:-2] + "-units.npz"); ks, at = Z["slabs"].tolist(), Z["at"]; G = [np.load(f"{D}/{k}.geo.npz") for k in ks]; U = np.loadtxt("umb0.txt")
pl = np.concatenate([at[i] + np.arange(len(g["c"])) for i, g in enumerate(G)]); C = np.concatenate([g["c"] for g in G]).astype("f8"); V = np.concatenate([g["v"] for g in G]).astype("f8"); fa = np.concatenate([g["faces"] for g in G]).astype("f8"); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6); z = C[:, 0] * 2; R = C[:, 1:] * 2 - np.c_[np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])]; V *= np.sign((V[:, 1:] * R).sum(1))[:, None]
ch = {}
def chunk(k):
    if k not in ch: f = f"{RAW}/{k[0]}_{k[1]}_{k[2]}"; ch[k] = np.fromfile(f, "u1").reshape(128, 128, 128) if os.path.exists(f) and os.path.getsize(f) else None
    return ch[k]
def scan(P):   # grey at places in cells (level 1), nearest
    q = np.rint(P).astype("i8"); o = np.zeros(len(q), "u1"); b = q >> 7; key = (b[:, 0] << 40) + (b[:, 1] << 20) + b[:, 2]; s = np.argsort(key, kind="stable"); u, i = np.unique(key[s], return_index=True)
    def one(j): e = s[i[j]:(i[j + 1] if j + 1 < len(i) else len(s))]; k = tuple(b[e[0]]); v = chunk(k); r = q[e] & 127; o[e] = 0 if v is None else v[r[:, 0], r[:, 1], r[:, 2]]
    with ThreadPoolExecutor(24) as p: list(p.map(one, range(len(u))))
    return o
big = np.nonzero((fa > 60) & (z > float(os.environ.get("Z0", 0))) & (z < float(os.environ.get("Z1", 1e9))))[0]; Q = big[np.random.default_rng(5).permutation(len(big))[:N]]; B = np.nonzero(fa > 40)[0]; tree = cKDTree(C[B]); M1 = None; HMAX = 1200 / (2 * UM); near = tree.query(C[Q][:, None] + V[Q][:, None] * np.arange(2, HMAX, 2.)[None, :, None], 4, distance_upper_bound=7, workers=40)
d, j = near; H = d.shape[1]; ok = np.isfinite(d); j = np.where(ok, B[np.minimum(j, len(B) - 1)], 0); e = C[j] - C[Q][:, None, None]; h = (e * V[Q][:, None, None]).sum(3); lat = np.linalg.norm(e - h[..., None] * V[Q][:, None, None], axis=3); ok &= (h > 1.5) & (lat < 7) & ((V[j] * V[Q][:, None, None]).sum(3) > .8); h = np.where(ok, h, 1e9).reshape(len(Q), -1); j = j.reshape(len(Q), -1)
def between(a, b): t = np.linspace(0, 1, 41)[None, :, None]; X = C[a][:, None] * (1 - t) + C[b][:, None] * t; v = scan(X.reshape(-1, 3)).reshape(-1, 41).astype("f4"); L = abs(((C[b] - C[a]) * V[a]).sum(1)) * 2 * UM; return np.clip(v - 45, 0, None).mean(1) * L, L, v.min(1), (v < 65).mean(1)
first = np.where(h >= 3, h, 1e9).argmin(1); r = np.arange(len(Q)); has = (h[r, first] >= 3) & (h[r, first] < 1e8)   # nearer than 3 cells (56 um) it is the same sheet beside
for f in AV[3:]:
    n = np.fromfile(f, "i4")[pl]; g = n[j[r, first]] - n[Q]; o = 1 if ((g == 1) & has).sum() > ((g == -1) & has).sum() else -1; y = np.where(n[j] == n[Q][:, None] + o, h, 1e9); i = y.argmin(1); k = y[r, i] < 1e8; m, L, mn, air = between(Q[k], j[r, i][k]); same = has & (g == 0)
    if M1 is None: one = (air == 0) & (mn > 80) & (L > 70) & (L < 130); M1 = np.median(m[one]); print(f"one sheet: {M1:.0f} grey um ({one.sum()} places); patches asked {len(Q)}", flush=True)
    s = m / M1
    if f == AV[3]: mf = between(Q[has], j[r, first][has])[0] / M1; print("papyrus from each patch to the nearest one outwards, whatever its number, in sheets, 10 25 50 75 90 %:", np.percentile(mf, [10, 25, 50, 75, 90]).round(2).tolist(), flush=True)
    G1 = (g * o)[has]; e = np.clip(np.rint(mf), 0, 9); sh = lambda w, x: x[w].mean() if w.any() else np.nan
    print(f"{os.path.basename(f)}: next turn found {k.mean():.4f}, distance um {np.median(L):.0f}; between: 1.5 sheets and more {np.mean(s >= 1.5):.4f}, 2.5 {np.mean(s >= 2.5):.4f}, under half {np.mean(s < .5):.4f}, .75 to 1.25 {np.mean((s > .75) & (s < 1.25)):.4f} | nearest patch outwards: same number {np.mean(G1 == 0):.4f} (of these .75 of a sheet and more between {sh(G1 == 0, mf >= .75):.3f}), one on {np.mean(G1 == 1):.4f} (1.5 and more {sh(G1 == 1, mf >= 1.5):.3f}, under half {sh(G1 == 1, mf < .5):.3f}), two and more on {np.mean(G1 > 1):.4f} (under 1.5 {sh(G1 > 1, mf < 1.5):.3f}), wrong way {np.mean(G1 < 0):.4f} | too few turns by the scan {np.mean(e > np.maximum(G1, 0)):.4f}, too many {np.mean((e < G1) & (e > 0)):.4f}, right {np.mean(e == G1):.4f}", flush=True)
