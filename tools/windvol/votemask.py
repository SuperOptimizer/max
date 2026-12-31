"""votemask.py DIR NZ NY NX OUT [WORKERS]: where the scroll is, out of the votes alone (no scan is read): blocks of 32 voxels in which v3 sees papyrus (pap.zst of every slab in DIR, every 4th plane of cells),
the bodies of a twentieth of the largest and more, holes closed (over 6 blocks, then plane by plane), widened by 2 blocks. OUT: 8 int64 (32, 0, 0, 0, the blocks, 0) and a byte a block, as `uw dense --mask` reads it.
NZ NY NX: the size of the strip's level in voxels. A holder or a tube that v3 takes for papyrus is in it too, if it touches the scroll or is large."""
import sys, numpy as np, zstandard
from multiprocessing import Pool
from scipy import ndimage as nd
B = 32; HOP = 4
def slab(a):   # one slab: papyrus cells in each block, of the planes looked at, and how many cells were looked at
    d, f, o, n, shape = a; nz, ny, nx = (n[0] - 128) // 2, n[1] // 2, n[2] // 2; bs = (nx + 7) // 8; rd = zstandard.ZstdDecompressor().stream_reader(open(f"{d}/{f}/pap.zst", "rb")); H = np.zeros(shape, "u4"); oy, ox = o[1] // 2, o[2] // 2
    by, bx = (np.arange(ny) + oy) // 16, (np.arange(nx) + ox) // 16; ey, ex = np.flatnonzero(np.r_[True, np.diff(by) > 0]), np.flatnonzero(np.r_[True, np.diff(bx) > 0])
    for z in range(nz):
        b = bytearray()
        while len(b) < ny * bs:
            c = rd.read(ny * bs - len(b))
            if not c: return H
            b += c
        if z % HOP: continue
        p = np.unpackbits(np.frombuffer(bytes(b), "u1").reshape(ny, bs), axis=1)[:, :nx]; q = np.add.reduceat(np.add.reduceat(p, ey, 0, dtype="u4"), ex, 1); y, x = by[ey], bx[ex]; ky, kx = y < shape[1], x < shape[2]; k = (o[0] // 2 + z) // 16
        if k < shape[0]: H[k][np.ix_(y[ky], x[kx])] += q[np.ix_(ky, kx)]
    return H
def mask(d, size, out, workers=8, least=.1):
    s = [l.split("\t") for l in open(d + "/slabs.tsv").read().split("\n")[1:] if l]; shape = tuple(-(-v // B) for v in size); H = np.zeros(shape, "u4")
    with Pool(workers) as p:
        for h in p.imap_unordered(slab, [(d, r[0], [int(v) for v in r[1:4]], [int(v) for v in r[4:7]], shape) for r in s]): H += h
    a = H > least * 16 * 16 * 16 / HOP; l, _ = nd.label(a); n = np.bincount(l.ravel()); n[0] = 0; a = np.isin(l, np.flatnonzero(n >= max(64, .05 * n.max()))); b = nd.binary_closing(np.pad(a, 8), nd.generate_binary_structure(3, 1), 6)[8:-8, 8:-8, 8:-8] | a
    b = np.array([nd.binary_fill_holes(p) for p in b]); m = nd.binary_dilation(b, nd.generate_binary_structure(3, 2), 2); open(out, "wb").write(np.array([B, 0, 0, 0, *shape, 0], "i8").tobytes() + m.astype("u1").tobytes()); return dict(papyrus=round(float(a.mean()), 4), closed=round(float(b.mean()), 4), widened=round(float(m.mean()), 4), bodies=np.sort(n)[::-1][:4].tolist())
if __name__ == "__main__": print(mask(sys.argv[1], [int(v) for v in sys.argv[2:5]], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 8))
