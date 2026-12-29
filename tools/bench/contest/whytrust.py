"""whytrust.py NAME BOX ...: why papyrus is not trusted in judged boxes (form L, cut 0: a place is trusted if no loop link of its patch or of the patches linked to it is missed). A look, nothing is tuned by it. BOX: f-NAME-graph.npz, norm.npy, fit-sp.u8.
Missed links by kind: along a sheet or to the next one; and by cause: the same two patches also have a link with another step that is met (the grids, or two places on one border, are at odds), or not (every link between the two says the same, but the loops around do not close). Trusted share if one kind or cause alone counted"""
import sys, numpy as np
sys.path.insert(0, "max/tools/bench"); from votemark import Box, Mark
A = sys.argv; nm = A[1]; rng = np.random.default_rng(15); W = np.zeros((2, 2, 2)); N = np.zeros((2, 2, 2)); H = []; S = []
for D in A[2:]:
    x, m = Box(D), Mark(D, nm); C = x.places(20000, rng); p = m.at(C, x.nrm(C)); Z = np.load(f"{D}/f-{nm}-graph.npz"); Q, c, P = Z["Q"][:int(Z["L"])], Z["c"], int(Z["P"]); w = Q["w"].astype("f8"); a, b = np.minimum(Q["a"], Q["b"]).astype("i8"), np.maximum(Q["a"], Q["b"]).astype("i8"); ms = c[Q["b"]] - c[Q["a"]] != Q["k"]; nx = Q["k"] != 0
    u, i = np.unique(a * P + b, return_inverse=True); met = np.bincount(i, ~ms, len(u)) > 0; odd = ms & met[i]
    for s in (0, 1):
        for j, g in enumerate((odd, ms & ~odd)): W[s, 0, j] += w[(nx == s) & g].sum(); N[s, 0, j] += ((nx == s) & g).sum()
        W[s, 1, 0] += w[nx == s].sum(); N[s, 1, 0] += (nx == s).sum()
    na, nb = u // P, u % P; pool = lambda v: v + np.bincount(na, v[nb], P) + np.bincount(nb, v[na], P); q = np.maximum(p, 0)
    def share(g): v = np.bincount(Q["a"], w * g, P) + np.bincount(Q["b"], w * g, P); f = pool(v); return ((p >= 0) & (f[q] <= 1e-9)).mean()
    un = (pool(np.bincount(Q["a"], w * ms, P) + np.bincount(Q["b"], w * ms, P)) / np.maximum(pool(np.bincount(Q["a"], w, P) + np.bincount(Q["b"], w, P)), 1e-9))[q]
    H.append([share(ms), share(ms & ~nx), share(ms & nx), share(odd), share(ms & ~odd)]); S.append(np.stack([p >= 0, un, (np.bincount(Q["a"], None, P) + np.bincount(Q["b"], None, P))[q], np.fromfile(D + "/fit-sp.u8", "u1").reshape(tuple(x.n // 2))[tuple((C // 2).astype(int))] / (4 * 3 ** -.5)]).T)
H = np.array(H).mean(0); V = np.concatenate(S)
print(f"{len(A) - 2} boxes, {nm}: no patch near {1 - V[:, 0].mean():.3f}; links of a patch, middle {np.median(V[:, 2]):.0f}; weight missed near a place, 25 50 75 %: {np.percentile(V[:, 1], [25, 50, 75]).round(4)}")
for s, n in ((0, "along a sheet"), (1, "to the next sheet")): print(f"  links {n}: {W[s, 1, 0] / W[:, 1, 0].sum():.3f} of the weight, {N[s, 1, 0] / N[:, 1, 0].sum():.3f} of the number; missed by weight {W[s, 0].sum() / W[s, 1, 0]:.4f}, by number {N[s, 0].sum() / N[s, 1, 0]:.4f}; of the missed number, the pair also has a met link {N[s, 0, 0] / max(N[s, 0].sum(), 1):.3f}")
print(f"  trusted {H[0]:.3f}; if links along a sheet alone counted {H[1]:.3f}, to the next sheet alone {H[2]:.3f}; if only pairs at odds counted {H[3]:.3f}, only loops that do not close {H[4]:.3f}")
sp = V[:, 3]; tr = (V[:, 0] > 0) & (V[:, 1] <= 1e-9); print("  sheets' distance, voxels | share of places, trusted:", "; ".join(f"{a:g}-{b:g}: {((sp >= a) & (sp < b)).mean():.2f}, {tr[(sp >= a) & (sp < b)].mean():.2f}" for a, b in zip((0, 11, 13, 15, 18, 22), (11, 13, 15, 18, 22, 300)) if ((sp >= a) & (sp < b)).sum() > 50))
