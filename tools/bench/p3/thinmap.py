"""thinmap.py pack OUT FILE [NP] | unpack FILE OUT | test OUT FILE: an unwrapped map (surfmap.py's OUT.xyz.f4, .txt, .g .kind .grit) for a slow line: positions at every second row and column, to 1/16 cell (1.2 um), the u8 maps whole; about a quarter of mappack.py's file. unpack writes the same grid back: between the kept places positions are drawn in a straight line; where one of them is missing, from those that are there; no position where the grade is 0. test: how far the filled-up surface lies from the true one, by grade, in voxels of 2.34 um (all of it, and along the normal of the sheet). Only for reading ink: pictures and measures of the surface use the full map"""
import sys, os, json, numpy as np, zstandard as zs
from multiprocessing import Pool
B = 2048; S = 16.
def part(t):
    O, h, w, a = t; P = np.asarray(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[::2, 2 * a:2 * (a + B):2]); ok = np.isfinite(P[..., 0]); q = np.where(ok[..., None], np.rint(P * S), 0).astype("i4")
    for i in range(1, q.shape[1]): m = ~ok[:, i]; q[m, i] = q[m, i - 1]   # holes: the last value on, so that they cost nothing; which they are stands in the mask
    d = np.diff(np.diff(q, axis=1, prepend=0), axis=0, prepend=0); return zs.ZstdCompressor(12).compress(np.frombuffer(d.astype("<i4").tobytes(), "u1").reshape(-1, 4).T.tobytes()), zs.ZstdCompressor(12).compress(np.packbits(ok).tobytes())
def small(f): return zs.ZstdCompressor(12).compress(np.fromfile(f, "u1").tobytes())
def pack(O, F, NP=16):
    h, w = [int(v) for v in open(O + ".txt").read().split()[:2]]; ex = [e for e in ("g", "kind", "grit") if os.path.exists(f"{O}.{e}.u8")]
    with Pool(NP) as p: X = p.map(part, [(O, h, w, a) for a in range(0, -(-w // 2), B)], 1); U = p.map(small, [f"{O}.{e}.u8" for e in ex], 1)
    with open(F, "wb") as f: f.write((json.dumps(dict(thin=2, txt=open(O + ".txt").read(), h=h, w=w, block=B, scale=S, xyz=[len(x[0]) for x in X], ok=[len(x[1]) for x in X], u8=dict(zip(ex, map(len, U))))) + "\n").encode()); [f.write(x[0]) for x in X]; [f.write(x[1]) for x in X]; [f.write(u) for u in U]
    print(f"{F}: {os.path.getsize(F) / 1e6:.0f} MB")
def unpack(F, O):
    f = open(F, "rb"); j = json.loads(f.readline()); h, w = j["h"], j["w"]; hh, ww = -(-h // 2), -(-w // 2); D = zs.ZstdDecompressor(); open(O + ".txt", "w").write(j["txt"]); P = np.empty((hh, ww + 1, 3), "f4"); n = len(j["xyz"]); X = [f.read(v) for v in j["xyz"]]; K = [f.read(v) for v in j["ok"]]
    for i in range(n): a = i * j["block"]; b = min(a + j["block"], ww); d = np.frombuffer(D.decompress(X[i]), "u1").reshape(4, -1).T.copy().view("<i4").reshape(hh, b - a, 3); q = np.cumsum(np.cumsum(d, 0, dtype="i4"), 1, dtype="i4") / np.float32(j["scale"]); m = np.unpackbits(np.frombuffer(D.decompress(K[i]), "u1"), count=hh * (b - a)).reshape(hh, b - a) > 0; q[~m] = np.nan; P[:, a:b] = q
    P[:, ww] = np.nan; U = {}
    for e, v in j["u8"].items(): U[e] = np.frombuffer(D.decompress(f.read(v)), "u1").reshape(h, w); U[e].tofile(f"{O}.{e}.u8")
    G = U["g"]; M = np.memmap(O + ".xyz.f4", "f4", "w+", shape=(h, w, 3)); N = 4096
    for a in range(0, w, N):
        b = min(a + N, w); p = P[:, a // 2:-(-b // 2) + 1]; p = np.concatenate([p, np.full((1,) + p.shape[1:], np.nan, "f4")]); k = np.isfinite(p[..., :1]); v = np.where(k, p, 0); s = np.zeros((h, b - a, 3), "f4"); c = np.zeros((h, b - a, 1), "f4"); y, x = np.arange(h)[:, None], np.arange(b - a)[None]
        for dy in (0, 1):
            for dx in (0, 1): s += v[(y + dy * (y & 1)) // 2, (x + dx * (x & 1)) // 2]; c += k[(y + dy * (y & 1)) // 2, (x + dx * (x & 1)) // 2]
        r = np.where(c > 0, s / np.maximum(c, 1), np.nan); r[G[:, a:b] == 0] = np.nan; M[:, a:b] = r
    M.flush(); return j
def test(O, F):
    T = O + "-thin"; pack(O, F); unpack(F, T); h, w = [int(v) for v in open(O + ".txt").read().split()[:2]]; A, C = (np.memmap(q + ".xyz.f4", "f4", "r", shape=(h, w, 3)) for q in (O, T)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); R = {1: [], 2: [], 3: []}; lost = 0
    for a in range(0, w - 512, max(w // 60, 512)):
        p, q, g = np.asarray(A[:, a:a + 512]), np.asarray(C[:, a:a + 512]), np.asarray(G[:, a:a + 512]); d = p - q; n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9; e = np.linalg.norm(d, axis=2) * 8; f = abs((d * n).sum(2)) * 8; lost += (np.isfinite(p[..., 0]) & (g > 0) & ~np.isfinite(q[..., 0])).sum()
        for v in R: i = (g == v) & np.isfinite(e) & np.isfinite(f); R[v].append(np.stack([e[i], f[i]]))
    for v in R: r = np.concatenate(R[v], 1); print(f"grade {v}: off, voxels of 2.34 um: median {np.median(r[0]):.2f}, 99 % {np.percentile(r[0], 99):.2f}; across the sheet median {np.median(r[1]):.2f}, 99 % {np.percentile(r[1], 99):.2f}, over 2 {np.mean(r[1] > 2):.4f}")
    print("places lost:", lost); [os.remove(f"{T}{e}") for e in (".xyz.f4", ".txt", ".g.u8", ".kind.u8", ".grit.u8") if os.path.exists(T + e)]
if __name__ == "__main__": a = sys.argv; {"pack": lambda: pack(a[2], a[3], *map(int, a[4:5])), "unpack": lambda: unpack(a[2], a[3]), "test": lambda: test(a[2], a[3])}[a[1]]()
