"""nextlook.py J COUNT.n ..: counts of the same slabs side by side, before anything is laid. Of v3's links at v3's own weights: missed along a sheet; to the next sheet, given fewer turns than asked, given more, by two or more. And by the patches' places alone, no link asked: each patch's nearest neighbour outwards, .6 to 1.6 sheet distances along its normal, is it one turn on (right), on the same number (two sheets, one number), or the wrong way? BEND=sheets.tsv: turns between sheets counted by eye (z y x in voxels, the first is 0)"""
import sys, os, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from scipy.spatial import cKDTree
D = AV[1]; ks = np.load(AV[2][:-2] + "-units.npz")["slabs"].tolist(); E, S, at, ne = J.joined(D, ks); w = E["w"].astype("f8"); net = J.net(E, S); al = net == 0; nx = abs(net) == 1; U = np.loadtxt("umb0.txt"); sen = float(open("w/sense").read()) if os.path.exists("w/sense") else float(os.environ["SENSE"])
G = [np.load(f"{D}/{k}.geo.npz") for k in ks]; pl = np.concatenate([at[i] + np.arange(len(g["c"])) for i, g in enumerate(G)]); C = np.concatenate([g["c"] for g in G]); V = np.concatenate([g["v"] for g in G]); fa = np.concatenate([g["faces"] for g in G]).astype("f8"); sp = np.concatenate([np.load(f"{D}/{k}.spc.npy")[:len(g["c"])] for k, g in zip(ks, G)]) / 8.
V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6); z = C[:, 0] * 2; R = C[:, 1:] * 2 - np.c_[np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])]; V *= np.sign((V[:, 1:] * R).sum(1))[:, None]   # normals outwards
big = np.nonzero((fa > 60) & (sp > 2))[0]; q = big[np.random.default_rng(3).permutation(len(big))[:400000]]; tree = cKDTree(C[big]); d, j = tree.query(C[q] + V[q] * sp[q][:, None], 6, distance_upper_bound=6); ok = np.isfinite(d); j[~ok] = 0; p = big[j]; e = C[p] - C[q][:, None]; h = (e * V[q][:, None]).sum(2); s = np.linalg.norm(e - h[..., None] * V[q][:, None], axis=2); ok &= (h > .6 * sp[q][:, None]) & (h < 1.6 * sp[q][:, None]) & (s < 6) & ((V[p] * V[q][:, None]).sum(2) > .85); first = np.where(ok, h, 99).argmin(1); ok = ok[np.arange(len(q)), first]; a, b = pl[q[ok]], pl[p[np.arange(len(q)), first][ok]]
B = [l.split("\t") for l in open(os.environ["BEND"]) if l[0] not in "#z"] if "BEND" in os.environ else []
ts = {}
for f in AV[2:]:
    c = np.fromfile(f, "i4"); x = (c[E["b"]] - c[E["a"]] - E["k"]) * np.sign(net); T = w[nx].sum(); say = [f"{os.path.basename(f)}: along a sheet missed {w[al & (c[E['b']] != c[E['a']])].sum() / w[al].sum():.4f} | to the next: fewer turns than v3 {w[nx & (x < 0)].sum() / T:.4f} (by two and more {w[nx & (x < -1)].sum() / T:.4f}), more {w[nx & (x > 0)].sum() / T:.4f}"]
    g = c[b] - c[a]; v = np.bincount(np.clip(g, -3, 3) + 3, minlength=7) / len(g); o = 1 if v[4] > v[2] else -1; say.append(f"neighbours outwards, by place ({len(g)}): one on {v[3 + o]:.4f}, same number {v[3]:.4f}, wrong way {(v[3 - o] + v[3 - 2 * o] + v[3 - 3 * o]):.4f}, two and more on {(v[3 + 2 * o] + v[3 + 3 * o]):.4f}")
    if B:
        t2 = cKDTree(C); r = {}
        for l in B:
            P = np.array([float(l[0]) / 2, float(l[1]) / 2, float(l[2]) / 2]); i = np.array(t2.query_ball_point(P, 14)); i = i[fa[i] > 30]; n_ = abs(((C[i] - P) * V[i]).sum(1)); i = i[n_ < 3]; n_ = n_[n_ < 3]; r.setdefault(l[0], []).append(int(c[pl[i[(n_ + np.linalg.norm(C[i] - P, axis=1) / 4).argmin()]]]) if len(i) else None)
        for z_, m in r.items(): say.append(f"bend z {z_}: turns from the first sheet " + " ".join("-" if y is None or m[0] is None else str(abs(m[0] - y) if (m[0] - y) * (m[0] - m[-1]) >= 0 else -abs(m[0] - y)) for y in m))
    print("\n   ".join(say), flush=True)
