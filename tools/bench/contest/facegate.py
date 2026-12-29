"""facegate.py J KLO KHI U.n [TABLE.tsv [TILES.tsv]]: the gate before an unwrap goes out: does the count of turns slip at the faces of units.py's cubes (512 voxels of the level it was solved on)?
Share of the links' weight the count leaves unmet, for links that cross a face in z, y or x, against those across planes 200 and 256 voxels off. U.n: the joint count (slabs KLO .. KHI in turn). SUF=.old.npy, without U.n: J/K.old.npy, a count a slab, -2^30 where nothing was laid.
FAILS (exit 2) if on any axis the faces' share is over 1.5 times that beside them and over it by more than .005; or if one face (with a hundredth of its axis' weight) gives up over .06 and over three times what lies beside on that axis.
Paris 3 of 2026-12-26: .120 against .013 in z, fails; PHerc0358 with the mended count: .029 against .023, holds (docs/unroll.md).
TABLE: axis, place (voxels of that level), share, weight, turns, bad 0/1. turns: how far the side of the greater coordinate is counted too high against the other, the mean over what is unmet, and the commonest value.
TILES: the same for each 512 x 512 bit of a face with share over .05: axis, place, and where it begins on the two other axes (in the order z y x)"""
import sys, os, numpy as np
LK = [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]; J, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = os.environ.get("SUF"); U = None if S else np.fromfile(sys.argv[4], "i4"); T = sys.argv[4 if S else 5:]; OFF = (0, 200, 256); N = np.zeros((3, 3, 2)); P = {}; Q = {}; tot = np.zeros(2); at = 0; V = 9   # turns -V .. V
def add(D, key, e, w):
    u, i = np.unique(key, axis=0, return_inverse=True); h = np.bincount(i.ravel() * (2 * V + 1) + np.clip(e, -V, V) + V, w, len(u) * (2 * V + 1)).reshape(len(u), 2 * V + 1)   # (a small slab may have no link over a face)
    for v, x in zip(map(tuple, u.tolist()), h): D[v] = D[v] + x if v in D else x
for k in range(lo, hi + 1):
    f = open(f"{J}/{k}.g", "rb"); n, m = map(int, f.readline().split()[1:]); f.seek(4 * n, 1); L = np.fromfile(f, LK, m); g = np.load(f"{J}/{k}.geo.npz"); c = np.load(f"{J}/{k}{S}") if S else U[at:at + n]; at += n; r = len(g["c"]); q = np.full((n, 3), np.nan, "f4"); q[:r] = g["c"] * 2; q[:r][g["faces"] == 0] = np.nan
    a, b = L["a"], L["b"]; ok = np.isfinite(q[a, 0]) & np.isfinite(q[b, 0]) & (c[a] > -2 ** 29) & (c[b] > -2 ** 29); a, b, w = a[ok], b[ok], L["w"][ok].astype("f8"); e = c[b] - c[a] - L["k"][ok]; bad = e != 0; tot += (w * bad).sum(), w.sum(); p0, p1 = q[a], q[b]
    for i, o in enumerate(OFF):
        for d in range(3):
            x = np.floor((p0[:, d] + o) / 512) != np.floor((p1[:, d] + o) / 512); N[i, d] += (w * (x & bad)).sum(), (w * x).sum()
            if i == 0:
                h = (np.maximum(p0[x, d], p1[x, d]) // 512).astype(int) * 512; s = np.where(p1[x, d] > p0[x, d], 1, -1) * e[x]; o2 = [v for v in range(3) if v != d]; mid = ((p0[x][:, o2] + p1[x][:, o2]) / 2 // 512).astype(int) * 512; A = np.full(len(h), d); add(P, np.stack([A, h], 1), s, w[x]); add(Q, np.column_stack([A, h, mid]), s, w[x])
assert S or at == len(U), (at, len(U)); R = N[..., 0] / np.maximum(N[..., 1], 1); side = R[1:].mean(0); fail = []; un = lambda t: 1 - t[V] / max(t.sum(), 1e-9)
def turns(t): z = t.copy(); z[V] = 0; return (z * np.arange(-V, V + 1)).sum() / max(z.sum(), 1e-9), int(z.argmax()) - V if z.sum() else 0
print(f"links unmet {tot[0] / tot[1]:.4f}; at the cubes' faces " + ", ".join(f"{x} {R[0, d]:.4f} (beside {R[1, d]:.4f}, {R[2, d]:.4f})" for d, x in enumerate("zyx")))
for d, x in enumerate("zyx"): R[0, d] > max(1.5 * side[d], side[d] + .005) and fail.append(f"{x} faces {R[0, d]:.4f} against {side[d]:.4f}")
B = {}; big = lambda k: P[k].sum() > .01 * N[0, k[0], 1]
for k in sorted(P): B[k] = bool(un(P[k]) > max(.06, 3 * side[k[0]]) and big(k)); B[k] and fail.append(f"{'zyx'[k[0]]} {k[1]}: {un(P[k]):.3f}")
print("GATE " + ("FAILS: " + "; ".join(fail) if fail else "HOLDS")); print("the worst faces: " + ", ".join(f"{'zyx'[k[0]]} {k[1]} {un(P[k]):.3f}" for k in sorted(filter(big, P), key=lambda k: -un(P[k]))[:12]))
if T: open(T[0], "w", newline="\n").write("axis\tplace\tshare\tweight\tturns_mean\tturns_most\tbad\n" + "".join("%s\t%d\t%.4f\t%.0f\t%.2f\t%d\t%d\n" % ("zyx"[k[0]], k[1], un(P[k]), P[k].sum(), *turns(P[k]), B[k]) for k in sorted(P)))
if len(T) > 1: open(T[1], "w", newline="\n").write("axis\tplace\tother1\tother2\tshare\tweight\tturns_mean\tturns_most\n" + "".join("%s\t%d\t%d\t%d\t%.3f\t%.0f\t%.2f\t%d\n" % ("zyx"[k[0]], *k[1:], un(Q[k]), Q[k].sum(), *turns(Q[k])) for k in sorted(Q) if un(Q[k]) > .05))
sys.exit(2 if fail else 0)
