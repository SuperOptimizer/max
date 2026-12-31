"""readwind.py DIR Z Y X NZ NY NX [OUT.npz]: a window of a dense winding volume, in cells (2 voxels of the scan named in the README) counted from the scan's first voxel. As a module: W, K = window(DIR, (z, y, x), (nz, ny, nx)).
W: float32, turns from the centre line outwards, nan outside the scroll. K: uint8, kinds and marks (README). Needs numpy, and zstandard or volcomp_zarr. DIR holds the volume in one of two forms:
DIR/dense.zarr, or DIR itself: a zarr v3 group of the arrays winding (int32, turns x 256) and kinds (uint8; 5: outside, no winding), whose cell (z, y, x) is that of the scan; chunks of 128^3 in volcomp, shards of 1024^3. volcomp_zarr: github.com/SuperOptimizer/volume-compressor,
from 1.5.0 on (python/README.md there says how to build it); with it and zarr installed zarr.open_group(...)["winding"][...] reads it as well. src/windzarr.c makes this form out of the other.
DIR/layers/zNNNNN: 64 planes a file from cell NNNNN on; 8 int64: first plane, planes, rows, columns, chunk (64), steps a turn (256), first voxel y, x; an int64 a chunk (rows of chunks): where its bytes end; the chunks, zstd: the first winding as int32, then for 64^3 cells the
low and the high bytes of the 16-bit steps from the cell before (along x; a row's first from the row before, a plane's first from the plane before), then the kinds. A chunk without bytes lies outside the scroll."""
import json, os, sys
import numpy as np
def crc32c(b, T=[]):
    if not T:
        for i in range(256):
            for _ in range(8): i = i >> 1 ^ (0x82F63B78 if i & 1 else 0)
            T.append(i)
    c = 0xFFFFFFFF
    for x in b: c = T[(c ^ x) & 255] ^ c >> 8
    return c ^ 0xFFFFFFFF
def chunk(f, n, i):   # chunk i of the n in an open shard: its bytes; None: it is not there
    m = os.fstat(f.fileno()).st_size; f.seek(max(0, m - 16 * n - 4)); x = f.read()
    if len(x) != 16 * n + 4 or crc32c(x[:-4]) != int.from_bytes(x[-4:], "little"): raise ValueError(f"{f.name} is cut short, or its index is damaged")
    o, l = (int(v) for v in np.frombuffer(x, "<u8", 2, 16 * i))
    if o == l == 2 ** 64 - 1: return None
    if o + l > m: raise ValueError(f"{f.name}: a chunk beyond its end")
    f.seek(o); return f.read(l)
def zwindow(g, at, size):
    from volcomp_zarr import decode, decode_typed
    if not os.path.exists(os.path.join(g, "zarr.json")): raise ValueError(f"{g} is not finished: it has no zarr.json")
    W = np.full(size, np.nan, "f4"); K = np.full(size, 5, "u1"); J = [json.load(open(os.path.join(g, a, "zarr.json"))) for a in ("winding", "kinds")]; n, s = J[1]["shape"], J[1]["chunk_grid"]["configuration"]["chunk_shape"][0]; b = s // 128
    if J[0]["shape"] != n or J[0]["chunk_grid"] != J[1]["chunk_grid"]: raise ValueError(f"{g}: two arrays of different grids")
    lo = [max(0, a) for a in at]; hi = [min(m, a + l) for m, a, l in zip(n, at, size)]
    if any(l >= h for l, h in zip(lo, hi)): return W, K
    for c in np.ndindex(*(-(-h // 128) - l // 128 for l, h in zip(lo, hi))):
        c = [int(v) + l // 128 for v, l in zip(c, lo)]; i = ((c[0] % b) * b + c[1] % b) * b + c[2] % b; r = []
        for a in ("winding", "kinds"):
            p = os.path.join(g, a, "c", *(str(v // b) for v in c))
            if os.path.exists(p):
                with open(p, "rb") as f: r.append(chunk(f, b ** 3, i))
            else: r.append(None)
        if r[0] is None and r[1] is None: continue
        if r[0] is None or r[1] is None: raise ValueError(f"{g}: chunk {c} is in one of the two arrays only")
        w = np.frombuffer(decode_typed(r[0], "int32"), "<i4").reshape(128, 128, 128); k = np.frombuffer(decode(r[1]), "u1").reshape(128, 128, 128); p = [max(l, 128 * v) for l, v in zip(lo, c)]; q = [min(h, 128 * v + 128) for h, v in zip(hi, c)]
        src = tuple(slice(x - 128 * v, y - 128 * v) for x, y, v in zip(p, q, c)); dst = tuple(slice(x - a, y - a) for x, y, a in zip(p, q, at)); K[dst] = k[src]; W[dst] = np.where(k[src] == 5, np.nan, w[src] / 256)
    return W, K
def window(d, at, size):
    for g in (d, os.path.join(d, "dense.zarr")):
        if os.path.exists(os.path.join(g, "winding", "zarr.json")): return zwindow(g, at, size)
    import zstandard
    W = np.full(size, np.nan, "f4"); K = np.full(size, 5, "u1"); d = os.path.join(d, "layers"); L = sorted(f for f in os.listdir(d) if f[0] == "z")
    for i, f in enumerate(L):
        p = int(f[1:])
        if p >= at[0] + size[0] or p + 64 <= at[0]: continue
        with open(os.path.join(d, f), "rb") as o:
            h = np.fromfile(o, "<i8", 8); s = int(h[4]); cy, cx = -(-h[2] // s), -(-h[3] // s); e = np.concatenate([[0], np.fromfile(o, "<i8", cy * cx)]); base = o.tell(); y0, x0 = int(h[6]) // 2, int(h[7]) // 2
            for c in range(max(0, (at[1] - y0) // s), min(cy, -(-(at[1] + size[1] - y0) // s))):
                for b in range(max(0, (at[2] - x0) // s), min(cx, -(-(at[2] + size[2] - x0) // s))):
                    q = c * cx + b
                    if e[q + 1] == e[q]: continue
                    o.seek(base + int(e[q])); r = zstandard.ZstdDecompressor().decompress(o.read(int(e[q + 1] - e[q])), 4 + 3 * s ** 3); n = s ** 3; u = np.frombuffer(r, "u1", offset=4)
                    w = (u[:n].astype("i4") | u[n:2 * n].view("i1").astype("i4") << 8).reshape(s, s, s).copy(); w[0, 0, 0] += np.frombuffer(r, "<i4", 1)[0]; w[:, 0, 0] = np.cumsum(w[:, 0, 0]); w[:, :, 0] = np.cumsum(w[:, :, 0], 1); w = np.cumsum(w, 2, dtype="i4"); k = u[2 * n:].reshape(s, s, s)
                    o3 = (p, y0 + c * s, x0 + b * s); m = (int(h[1]), min(s, int(h[2]) - c * s), min(s, int(h[3]) - b * s)); lo = [max(0, at[a] - o3[a]) for a in range(3)]; hi = [min(m[a], at[a] + size[a] - o3[a]) for a in range(3)]
                    if any(l >= g for l, g in zip(lo, hi)): continue
                    src = tuple(slice(l, g) for l, g in zip(lo, hi)); dst = tuple(slice(o3[a] + lo[a] - at[a], o3[a] + hi[a] - at[a]) for a in range(3)); K[dst] = k[src]; W[dst] = np.where(k[src] == 5, np.nan, w[src] / float(h[5]))
    return W, K
if __name__ == "__main__":
    a = [int(v) for v in sys.argv[2:8]]; W, K = window(sys.argv[1], a[:3], a[3:]); print("kinds:", {int(k): int((K & 7 == k).sum()) for k in np.unique(K & 7)}, "windings", np.nanmin(W) if np.isfinite(W).any() else None, "to", np.nanmax(W) if np.isfinite(W).any() else None)
    if len(sys.argv) > 8: np.savez_compressed(sys.argv[8], w=W, k=K)
