"""linkside.py NAME BOX ...: links to the next sheet (k not 0) that the solve misses: does the link count more turns than the solve between its two patches, or fewer? By spacing: a patch's own phase gradient (v3's, wrapped differences, mean vector over its cells), so alike on every scroll; no other net's density is read.
over: |k| more than the solve's step in the link's direction (the net adds a turn, or the solve lost one); under: fewer. Shares by number and by weight. Also links along a sheet, and the grey of the scan at the patch"""
import sys, numpy as np
nm = sys.argv[1]; Q_ = []; SP = ((0, 9), (9, 13), (13, 18), (18, 30), (30, 1e9))
for D in sys.argv[2:]:
    Z = np.load(f"{D}/f-{nm}-graph.npz"); F = np.load(f"{D}/f-{nm}.npz"); Q, c, P, lab = Z["Q"][:int(Z["L"])], Z["c"].astype("i8"), int(Z["P"]), Z["lab"]; ph = F["phi"].astype("f4") / 254; ok = lab >= 0; n = np.bincount(lab[ok], None, P); g = np.zeros((3, P)); w = np.zeros((3, P))
    for a in range(3):
        s0, s1 = [slice(None)] * 3, [slice(None)] * 3; s0[a], s1[a] = slice(None, -1), slice(1, None); s0, s1 = tuple(s0), tuple(s1); u = (lab[s0] == lab[s1]) & ok[s0]; d = ph[s1] - ph[s0]; d -= np.rint(d); g[a] = np.bincount(lab[s0][u], d[u], P); w[a] = np.bincount(lab[s0][u], None, P)
    sp = 2 / np.maximum(np.linalg.norm(g / np.maximum(w, 1), axis=0), 1e-4); ct = np.fromfile(D + "/ct.u8", "u1"); h = lab.shape; ct = ct.reshape([2 * v for v in h])[::2, ::2, ::2].astype("f4"); gr = np.bincount(lab[ok], ct[ok], P) / np.maximum(n, 1)
    a, b = Q["a"], Q["b"]; e = (n[a] > 0) & (n[b] > 0); a, b, k, wt = a[e], b[e], Q["k"][e].astype("i8"), Q["w"][e].astype("f8"); s = np.sign(k); d = (c[b] - c[a]) * np.where(s == 0, 1, s); r = np.abs(k) - d; s_ = np.sqrt(sp[a] * sp[b]); Q_.append(np.stack([k != 0, r, wt, s_, (gr[a] + gr[b]) / 2, np.abs(np.where(k == 0, c[b] - c[a], 0))]))
X, r, w, s, gr, d0 = np.concatenate(Q_, 1); x = X > 0; print(f"{nm}, {len(sys.argv) - 2} boxes: {x.sum()} links to the next sheet, middle spacing {np.median(s[x]):.1f} voxels; |k| over 1 never counted apart")
def row(n, g):
    if g.sum() < 300: return print(f"  {n}: {g.sum()} links")
    f = lambda m: f"{m[g].mean():.3f} / {(m * w)[g].sum() / w[g].sum():.3f}"; print(f"  {n}: {g.sum() / x.sum():.3f} of the links; missed {f(r != 0)}; over by one {f(r == 1)}, by two and more {f(r > 1)}; under by one {f(r == -1)}, more {f(r < -1)}; over : under by number {(r[g] > 0).sum() / max((r[g] < 0).sum(), 1):.2f}")
print(" (number / weight)"); row("all", x); [row(f"spacing {a:g} - {b:g}", x & (s >= a) & (s < b)) for a, b in SP]; [row(f"grey {a} - {b}", x & (gr >= a) & (gr < b)) for a, b in ((0, 70), (70, 90), (90, 110), (110, 130), (130, 256))]
y = ~x; print(f"  along a sheet: missed {(d0[y] != 0).mean():.4f} / {((d0 != 0) * w)[y].sum() / w[y].sum():.4f}; by spacing " + "; ".join(f"{a:g}-{b:g} {((d0 != 0) & y & (s >= a) & (s < b)).sum() / max((y & (s >= a) & (s < b)).sum(), 1):.4f}" for a, b in SP))
