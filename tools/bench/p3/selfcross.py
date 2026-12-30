"""selfcross.py OUT LAY.npz [N | all]: does the unwrapped surface (surfmap.py's map OUT, bridged) run through itself? Exactly: at N pixels (1 million) drawn at random, the two edges from the pixel to the next ones (along, up) against the triangles, two for each pixel, of every other bit of sheet near by (more than 2 cm away in the plane): a crossing is an edge that pierces one. By the grade of the pixel, of the worse of the two, and by how many turns the two bits lie apart. (A first version judged by heights over the nearest own points; pictures showed it called sheets close together or bent ones crossing.) Folds smaller than 2 cm are not looked for. With all: every square of the map thinned to each 4th pixel (.3 mm), and OUT.x.u8, that thinned map: 1 where another bit runs through. OUT-cross.npy: turns apart, both grades, the place (cells), its pixel (row, column) and the other's"""
import sys, os, numpy as np
O, L = sys.argv[1:3]; ALL = sys.argv[3:4] == ["all"]; N = int(sys.argv[3]) if len(sys.argv) > 3 and not ALL else 1000000; sys.argv = [sys.argv[0], O, L]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from scipy.spatial import cKDTree
from bridge import harmonic
h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); K_ = 4 if ALL else 1; ZS = 64 if ALL else 128; R = 24. if ALL else 9.
if ALL: X, G = np.array(X[::4, ::4]), np.array(G[::4, ::4])
FAR = 20. / (Q * K_ * 18.724e-3); TB = 8 // K_; HH, WW = G.shape
def rows(a):   # pixels whose square has four corners: where they lie, their squares' longest edge
    Y = np.asarray(X[:, a:a + 4097]); g = np.asarray(G[:, a:a + 4097]); k = np.isfinite(Y[..., 0]) & (g > 0); k = k[:-1, :-1] & k[1:, :-1] & k[:-1, 1:] & k[1:, 1:]; y, x = np.nonzero(k); gg = np.minimum(np.minimum(g[y, x], g[y + 1, x]), np.minimum(g[y, x + 1], g[y + 1, x + 1])); P = Y[y, x]; return P, np.stack([y, x + a], 1).astype("i4"), gg, np.maximum(np.linalg.norm(Y[y, x + 1] - P, axis=1), np.linalg.norm(Y[y + 1, x] - P, axis=1)).astype("f4")
def pierce(p, q, a, b, c):   # segments p q through triangles a b c
    d = q - p; e, f = b - a, c - a; n = np.cross(d, f); t = np.einsum("ij,ij->i", e, n); ok = abs(t) > 1e-9; t = np.where(ok, t, 1); s = p - a; u = np.einsum("ij,ij->i", s, n) / t; m = np.cross(s, e); v = np.einsum("ij,ij->i", d, m) / t; r = np.einsum("ij,ij->i", f, m) / t; return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (r >= 0) & (r <= 1)
def layer(z):
    m = np.nonzero((PZ >= z - R - 1) & (PZ < z + ZS + R + 1))[0]; p, uv, g = PP[m], UV[m], GG[m]; inn = np.nonzero((p[:, 0] >= z) & (p[:, 0] < z + ZS))[0]; dif = []
    if not len(inn): return np.zeros((0, 3), "i8"), np.zeros((0, 10))
    i = np.random.default_rng(abs(int(z))).choice(inn, len(inn) if ALL else max(int(len(inn) * N / len(PP)), 1), False); tr = cKDTree(p); out = np.zeros((len(i), 3), "i8"); out[:, 0] = g[i]; at = lambda k, dy, dx: X[uv[k, 0] + dy, uv[k, 1] + dx].astype("f8"); T = lambda k: TM[np.minimum(uv[k, 0] // TB, TM.shape[0] - 1), np.minimum(uv[k, 1] // TB, TM.shape[1] - 1)]
    nb = np.concatenate([[0], np.cumsum(tr.query_ball_point(p[i], R, return_length=True))]); cut = [0]   # 20,000 pixels at once, or fewer: 5 million pairs (bridged ground heaps thousands of pixels on one place: 48 GB in one process, 0358)
    while cut[-1] < len(i): cut.append(int(min(cut[-1] + 20000, len(i), max(cut[-1] + 1, np.searchsorted(nb, nb[cut[-1]] + 5e6, "right") - 1))))
    for c, ce in zip(cut, cut[1:]):
        I = i[c:ce]; q = tr.query_ball_point(p[I], R); a = np.repeat(np.arange(len(q)), [len(v) for v in q]); b = np.concatenate([np.asarray(v, "i8") for v in q]); e = np.linalg.norm((uv[I][a] - uv[b]).astype("f8"), axis=1) > FAR; a, b = a[e], b[e]
        if not len(a): continue
        hit = np.zeros(len(a), bool); P0, Pu, Pv = p[I].astype("f8"), at(I, 0, 1), at(I, 1, 0); A, B, C, D = p[b].astype("f8"), at(b, 0, 1), at(b, 1, 0), at(b, 1, 1)
        for E in (Pu, Pv):
            for t in ((A, B, C), (D, C, B)): hit |= pierce(P0[a], E[a], *t)
        a, b = a[hit], b[hit]; u, f = np.unique(a, return_index=True); o = b[f]; out[c + u, 1] = 1; gb = np.full(len(I), 3); np.minimum.at(gb, a, g[b]); out[c:ce, 2] = np.minimum(gb, g[I]); dif.append(np.c_[np.rint(T(o) - T(I[u])), g[o], g[I[u]], p[I[u]], uv[I[u]], uv[o]])
    return out if not ALL else np.c_[out[:, :3]].astype("i1"), (np.concatenate(dif) if dif else np.zeros((0, 10)))
if __name__ == "__main__":
    with Pool(int(os.environ.get("NP", 16))) as p: r = p.map(rows, range(0, WW - 1, 4096))
    PP, UV, GG, LN = (np.concatenate([q[i] for q in r]) for i in range(4)); PZ = PP[:, 0]; Z = np.load(L); m = Z["leaf"] == 0 if "leaf" in Z else np.ones(len(Z["U"]), bool); hh, ww = -(-h // 8), -(-w // 8); i = ((Z["U"][m, 1] - v0) / Q / 8).astype(int).clip(0, hh - 1) * ww + ((Z["U"][m, 0] - u0) / Q / 8).astype(int).clip(0, ww - 1); c = np.bincount(i, minlength=hh * ww); TM = harmonic((np.bincount(i, Z["T"][m], hh * ww) / np.maximum(c, 1)).reshape(hh, ww, 1).astype("f4"), c.reshape(hh, ww) > 0, np.ones((hh, ww), bool), 60)[..., 0]
    with Pool(int(os.environ.get("NP", 16))) as p: r = p.map(layer, np.arange(PZ.min() // ZS * ZS, PZ.max() + 1, ZS), 1)
    K = np.concatenate([q[1] for q in r]); r = np.concatenate([q[0] for q in r]); print(f"{len(PP)} squares of {Q * K_ * .018724:.3f} mm, {len(r)} looked at: another bit of the surface runs through {r[:, 1].mean():.5f} of them; edges by grade (3 2 1), cells, 50 99 %: {[np.percentile(LN[GG == g], [50, 99]).round(1).tolist() for g in (3, 2, 1) if (GG == g).any()]}")
    for g, n in ((3, "trusted"), (2, "most likely"), (1, "bridged")): m = r[:, 0] == g; b = r[:, 2] == g; print(f"  {n}: {m.sum()}, run through {r[m, 1].mean():.5f}; pairs whose worse side is {n}: {r[b, 1].sum() / len(r):.5f} of all")
    for nm, g in (("known ground both", K[:, 1:3].min(1) >= 2), ("one bridged", (K[:, 1:3] == 1).sum(1) == 1), ("both bridged", (K[:, 1:3] == 1).all(1))): q = abs(K[g, 0]); print(f"  {nm}: {g.sum()}; turns apart 0: {np.mean(q == 0):.2f}, 1: {np.mean(q == 1):.2f}, 2 - 3: {np.mean((q > 1) & (q < 4)):.2f}, more: {np.mean(q > 3):.2f}")
    if ALL: M = np.zeros((HH, WW), "u1"); i = K[:, 6:10].astype(int); M[i[:, 0], i[:, 1]] = 1; M[i[:, 2], i[:, 3]] = 1; M.tofile(O + ".x.u8"); print(f"marked: {M.sum() * (Q * K_ * 18.724e-4) ** 2:.1f} cm2")
    K[:, 6:10] *= K_; np.save(O + "-cross.npy", K.astype("f4"))
