"""readwind.py DIR Z Y X NZ NY NX [OUT.npz]: a window of a dense winding volume, in cells (2 voxels of the scan named in the README) counted from the scan's first voxel. As a module: W, K = window(DIR, (z, y, x), (nz, ny, nx)).
W: float32, turns from the centre line outwards, nan outside the scroll. K: uint8, kinds and marks (README). Needs numpy and zstandard.
DIR/layers/zNNNNN: 64 planes a file from cell NNNNN on; 8 int64: first plane, planes, rows, columns, chunk (64), steps a turn (256), first voxel y, x; an int64 a chunk (rows of chunks): where its bytes end; the chunks, zstd: the first winding as int32, then for 64^3 cells the
low and the high bytes of the 16-bit steps from the cell before (along x; a row's first from the row before, a plane's first from the plane before), then the kinds. A chunk without bytes lies outside the scroll."""
import os, sys
import numpy as np, zstandard
def window(d, at, size):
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
