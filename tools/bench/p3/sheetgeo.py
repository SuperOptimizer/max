"""sheetgeo.py HOME J K [NP]: a packed slab's patches as bits of sheet (docs/wsm.md, "The complete unwrap"): J/K.geo.npz: for each patch the middle c (cells of 2 voxels, the scroll's frame, z y x), the signed area v (its faces where the phase goes through 0, counted by axis and sense: length = area in cells^2, direction = the way the count grows), faces, and how many lie on papyrus. Each of NP workers (8) reads the packed streams itself and takes every NP-th block of 16 planes: 1.5 GB each"""
import sys, os, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from multiprocessing import Pool
def tables(H, k):
    b = J.un(f"{H}/{k}.labt.zst"); i = bytes(b[:80]).index(b"\n") + 1; bz, by, bx, *sh = map(int, bytes(b[:i]).split()[1:]); at = np.frombuffer(b[i:i + 8 * (bz * by * bx + 1)].tobytes(), "i8"); return bz, by, bx, at, np.frombuffer(b[i + 8 * len(at):].tobytes(), "i4"), sh or [0, 0, 0]
def work(a):
    H, k, me, np_ = a; _, y, ny, x, nx = J.T[k]; h = (J.NZ, ny // 2, nx // 2); bz, by, bx, at, tb, sh = tables(H, k); n = int(tb.max()) + 1; pl = h[1] * h[2]; w8 = (h[2] + 7) // 8; ps = [subprocess.Popen(["zstd", "-q", "-d", "-c", f"{H}/{k}.{e}.zst"], stdout=subprocess.PIPE, bufsize=1 << 22) for e in ("lab.u8", "dphi", "pap")]; zs = {}; F = np.zeros((8, n), "f8"); yb, xb = (np.arange(h[1])[:, None] + sh[1]) // 16, (np.arange(h[2])[None] + sh[2]) // 16
    def plane(z, keep):
        r = [p.stdout.read(m) if z < lim else b"" for p, m, lim in zip(ps, (pl, pl, h[1] * w8), (J.NZ, J.NZ, J.SP))]
        if not keep: return None
        l = np.frombuffer(r[0], "u1").reshape(h[1:]).astype("i8"); g = l > 0; b = ((z + sh[0]) // 16 * by + yb) * bx + xb; i = np.where(g, tb[np.minimum(at[b] + l - 1, len(tb) - 1)], -1); p = np.cumsum(np.frombuffer(r[1], "i1").reshape(h[1:]), axis=1, dtype="i1").astype("i2"); return i, p, np.unpackbits(np.frombuffer(r[2], "u1").reshape(h[1], w8), axis=1, count=h[2]) > 0 if z < J.SP else np.ones(h[1:], bool)
    def put(i0, p0, i1, p1, m, z, ax):   # faces inside one patch
        q = np.nonzero((i0 >= 0) & (i0 == i1) & ((p0 < 0) != (p1 < 0)) & (abs(p0 - p1) < 127)); j = i0[q]; a, b = p0[q].astype("f4"), p1[q].astype("f4"); s = np.sign(b - a); f = np.clip(a / (a - b + 1e-9), 0, 1); c = [np.full(len(j), z, "f4"), q[0].astype("f4"), q[1].astype("f4")]; c[ax] = c[ax] + f
        for d in range(3): F[d] += np.bincount(j, c[d], n)
        F[3 + ax] += np.bincount(j, s, n); F[6] += np.bincount(j, None, n); F[7] += np.bincount(j, m[q], n)
    last = None
    for z in range(J.NZ):
        own = z // 16 % np_ == me; need = own or (z % 16 == 0 and z and (z // 16 - 1) % np_ == me); P = plane(z, need)
        if last is not None and need: put(last[0], last[1], P[0], P[1], last[2], z - 1, 0)
        if own: i, p, m = P; put(i[:-1], p[:-1], i[1:], p[1:], m[:-1], z, 1); put(i[:, :-1], p[:, :-1], i[:, 1:], p[:, 1:], m[:, :-1], z, 2)
        last = P if own else None
    u = np.nonzero(F[6])[0]; return u, F[:, u], n
if __name__ == "__main__":
    H, D, k = AV[1], AV[2], int(AV[3]); np_ = int(AV[4]) if len(AV) > 4 else 8; o = f"{D}/{k}.geo.npz"
    if not os.path.exists(o):
        with Pool(np_) as q: r = q.map(work, [(H, k, i, np_) for i in range(np_)], 1)
        n = r[0][2]; F = np.zeros((8, n))
        for u, f, _ in r: F[:, u] += f
        g = F[6] > 0; c = np.where(g, F[:3] / np.maximum(F[6], 1), 0) + np.array([J.T[k][0] / 2 + .5, J.T[k][1] / 2 + .5, J.T[k][3] / 2 + .5])[:, None]; np.savez(f"{D}/tmpg{k}.npz", c=c.T.astype("f4"), v=F[3:6].T.astype("f4"), faces=F[6].astype("i4"), pap=F[7].astype("i4")); os.replace(f"{D}/tmpg{k}.npz", o); a = np.linalg.norm(F[3:6], axis=0) * J.C ** 2; J.say(f"slab {k}: {n} patches, {g.sum()} with a surface, {a.sum():.0f} cm2, by faces on papyrus {(a * F[7] / np.maximum(F[6], 1)).sum():.0f}")
