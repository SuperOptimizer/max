"""seamshare.py HOME J K CURED [CURED2 ..]: what slabs K and K + 1 share, counted anew from the votes (HOME) with every patch's sign put on its phase: joinslabs.py's digest counts it as read, and of a patch turned in one slab and not in the other (as read they looked opposite ways) blocksigns.py's turn can only leave the links out. CURED ..: the folders whose K.sgn.npz were applied, one after the other. J/K.npz is written anew"""
import sys, os, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV = sys.argv; sys.argv = AV[:1]
import joinslabs as Q, blocksigns as B
H, J, k = AV[1], AV[2], int(AV[3]); s, t = (np.prod([B.sg(c, i).astype("i2") for c in AV[4:] if os.path.exists(f"{c}/{i}.sgn.npz")], 0) for i in (k, k + 1)); z = dict(np.load(f"{J}/{k}.npz")); G = 0.
Q.A, Q.B = Q.load(H, k), Q.load(H, k + 1, 64); C = Q.cut(Q.A, Q.B)
def share(n):
    a, p = Q.ids(Q.A, n + Q.SP); b, q = Q.ids(Q.B, n); a, p, b, q = a[C[0]], p[C[0]], b[C[1]], q[C[1]]; g = (a >= 0) & (b >= 0); a, b = a[g], b[g]; p, q = p[g] * s[a], q[g] * t[b]; e = (p - q) / 254.; r = np.rint(e - G); v, c = np.unique((a.astype("i8") * (1 << 31) + b) * 5 + r.astype("i8") + 2, return_counts=True); return v, c, np.exp(2j * np.pi * e).sum(), np.exp(2j * np.pi * (p + q) / 254.).sum(), g.sum(), (abs(e - G - r) > .25).sum()
if __name__ == "__main__":
    with Q.Pool(12) as P:
        x = P.map(share, range(0, 64, 4)); w, m, n = (sum(v[i] for v in x) for i in (2, 3, 4)); print(f"slabs {k} and {k + 1} with the signs on: phases alike {abs(w) / n:.3f} at {np.angle(w) / 2 / np.pi:+.3f} turns (mirrored {abs(m) / n:.3f})")
    G = float(np.angle(w) / 2 / np.pi)
    with Q.Pool(12) as P: x = P.map(share, range(64))
    v, i = np.unique(np.concatenate([q[0] for q in x]), return_inverse=True); c = np.bincount(i, np.concatenate([q[1] for q in x])); n = sum(q[4] for q in x)
    old = z["oc"].sum(); z.update(oa=(v // 5 >> 31).astype("i4"), ob=(v // 5 & (1 << 31) - 1).astype("i4"), ok=(v % 5 - 2).astype("i4"), oc=c.astype("f4"), gauge=G); np.savez(f"{J}/tmps{k}.npz", **z); os.replace(f"{J}/tmps{k}.npz", f"{J}/{k}.npz")
    i, j, d, w = B.both(J, k); print(f"{n} shared cells, phase over .25 turn off on {sum(q[5] for q in x) / n:.4f}, {len(v)} pairs of patches (cells linked before {old:.0f}); one way {w[d > 0].sum() / w.sum():.4f}; count 0 in {c[z['ok'] == 0].sum() / c.sum():.4f}")
