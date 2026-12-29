"""residues.py PREFIX CT.u8 NZ NY NX OUT [Z0,Z1 [NUM.i16]]: where the phase itself contradicts itself (docs/wsm.md, "Walls and lines"): on every square of four cells of 2 voxels the wrapped phase steps round it add up to 0, or to +-1: a line runs through it, round which no whole numbers can close; every wall of the count ends on such lines.
On papyrus (all four cells 85 and over). Joined where they touch (26 neighbours): lines by their greatest extent. With NUM: the wall faces of that count on papyrus (neighbouring cells whose count steps by .5 and more), a cm3. OUT.npz: line cells (z y x of cells, line, extent); OUT.png: the lines of 64 voxels and over seen along z over the CT"""
import sys, numpy as np; from multiprocessing import Pool; from PIL import Image
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
A = sys.argv[1:]; PF, CT = A[:2]; S = tuple(int(v) for v in A[2:5]); OUT = A[5]; h = tuple(v // 2 for v in S); za, zb = (int(v) // 2 for v in (A[6].split(",") if len(A) > 6 else (0, S[0]))); NF = A[7] if len(A) > 7 else None
def part(z0):
    z1 = min(z0 + 8, zb); hi = min(z1 + 1, h[0]); ph = np.memmap(PF + ".phi.i8", "i1", "r", shape=h)[z0:hi].astype("i2"); ct = np.memmap(CT, "u1", "r", shape=S)[2 * z0:2 * hi].reshape(hi - z0, 2, h[1], 2, h[2], 2); m = np.zeros((hi - z0,) + h[1:], "u2")
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): m += ct[:, a, :, b, :, c]
    p = m >= 85 * 8; num = np.memmap(NF or PF + ".num.i16", "i2", "r", shape=h)[z0:hi]; p &= num > -32768; R = []; w = lambda d: np.where(d > 127, -1, np.where(d < -127, 1, 0)).astype("i1"); D = [w(np.diff(ph, axis=a)) for a in range(3)]; n = z1 - z0; walls = 0; F = num * 254 + ph.astype("i4")
    for a in range(3):
        d = abs(np.diff(F, axis=a)) > 127; s0 = tuple(slice(0, -1) if k == a else slice(None) for k in range(3)); s1 = tuple(slice(1, None) if k == a else slice(None) for k in range(3)); d &= p[s0] & p[s1]; walls += int(d[:n].sum())
        b, c = [k for k in range(3) if k != a]; cut = lambda X, k, e: X[tuple(slice(e, X.shape[j] if e else -1) if j == k else slice(None) for j in range(3))]
        r = cut(D[b], c, 0) + cut(D[c], b, 1) - cut(D[b], c, 1) - cut(D[c], b, 0); q = cut(cut(p, b, 0), c, 0) & cut(cut(p, b, 1), c, 0) & cut(cut(p, b, 0), c, 1) & cut(cut(p, b, 1), c, 1); i = np.argwhere((r != 0) & q); i = i[i[:, 0] < n]; i[:, 0] += z0; R.append(np.c_[i, np.full(len(i), a)])
    return np.concatenate(R), int(p[:n].sum()), walls
if __name__ == "__main__":
    with Pool(24) as P: Q = P.map(part, range(za, zb, 8), 1)
    R = np.concatenate([q[0] for q in Q]); cm3 = sum(q[1] for q in Q) * (2 * 9.362e-4) ** 3; walls = sum(q[2] for q in Q); C = np.unique(R[:, :3] @ np.array([h[1] * h[2], h[2], 1])); I, J = [], []
    for dz in (0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                o = (dz * h[1] + dy) * h[2] + dx
                if o <= 0: continue
                k = np.minimum(np.searchsorted(C, C + o), len(C) - 1); g = C[k] == C + o; I.append(np.nonzero(g)[0]); J.append(k[g])
    I, J = np.concatenate(I), np.concatenate(J); nl, lb = connected_components(coo_matrix((np.ones(len(I), "i1"), (I, J)), shape=(len(C),) * 2), directed=False); X = np.stack([C // (h[1] * h[2]), C // h[2] % h[1], C % h[2]], 1); ext = np.zeros(nl)
    for c in range(3): lo, hi = np.full(nl, 1 << 30), np.full(nl, -1); np.minimum.at(lo, lb, X[:, c]); np.maximum.at(hi, lb, X[:, c]); ext = np.maximum(ext, (hi - lo + 1) * 2)
    print(f"papyrus {cm3:.2f} cm3; squares that do not close {len(R)}, {len(R) / cm3:.0f} a cm3; lines {nl}, {nl / cm3:.0f} a cm3; wall faces {walls / cm3:.0f} a cm3, {walls * (2 * 9.362e-4) ** 2 / cm3:.3f} cm2 of wall a cm3")
    for a, b in ((0, 8), (8, 32), (32, 64), (64, 128), (128, 1 << 30)): k = (ext >= a) & (ext < b); print(f"  lines {a} - {b if b < 1 << 30 else 'more'} voxels: {k.sum()}, {k.sum() / cm3:.1f} a cm3, {k[lb].mean():.3f} of the line cells")
    np.savez_compressed(OUT + ".npz", cells=X.astype("i2"), line=lb.astype("i4"), extent=ext.astype("i4")); z = (za + zb); im = np.asarray(np.memmap(CT, "u1", "r", shape=S)[z, ::8, ::8]); im = np.repeat(im[..., None], 3, 2) // 2; k = ext[lb] >= 64; np.maximum.at(im[..., 0], (X[k, 1] // 4, X[k, 2] // 4), 255); Image.fromarray(im).save(OUT + ".png")
