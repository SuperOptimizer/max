"""flatdraw.py DIR C0 C1 DEPTH [DEPTH ..]: a laid strip drawn at the scan's own pitch, for a net that reads flat pictures (docs/fibre.md, 13)
DIR: ground.npz (X: z y x in voxels, a place every STEP (8) voxels; the piece of a published map), ct (the scan's pieces of 64^3 as tools/atlas/ct.py keeps them). Columns C0 .. C1 of the piece. DEPTH: voxels along the normal from the core outwards; b1.5: 1.5 voxels inside the sheet's back face, found at each place; v-1.5: 1.5 voxels inwards of DIR/vdepth.npy, a depth for every cell; va: the mean of v-1.5, v0 and v1.5; n3: the mean of the planes every 1.5 voxels from 3 below to 3 above vdepth; z3+5: the same round 5 voxels (z3: round the strip). Writes DIR/pic<DEPTH>.u8, [8 h, 8 w], 0: nothing there; more columns may be drawn into the same file later. MAX_BOX: box.exe; FLAT_CT: the pieces, if not DIR/ct"""
import sys, os, time, subprocess, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); from zr import read
if os.name == "nt": import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)   # lowest; box.exe gets it too
S = 8
def normals(X):   # the grid's, a little smoothed, outwards from the middle of the piece (which goes round it)
    from scipy.ndimage import uniform_filter; k = np.isfinite(X[..., 0]); q = np.maximum(uniform_filter(k.astype("f4"), 5), 1e-3); Y = np.stack([uniform_filter(np.where(k, X[..., i], 0), 5) / q for i in range(3)], -1); N = np.cross(np.gradient(Y, axis=0), np.gradient(Y, axis=1)); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6); R = X[..., 1:] - np.nanmean(X[..., 1:], (0, 1)); return (N * np.sign(np.nanmedian((N[..., 1:] * R).sum(-1)))).astype("f4")
def fine(A, r0, c0, h, w):   # a grid's values at the pixels r0 .. r0 + h, c0 .. c0 + w (pixel i: place i / S)
    r = np.minimum(np.arange(r0, r0 + h) / S, A.shape[0] - 1.0001); c = np.minimum(np.arange(c0, c0 + w) / S, A.shape[1] - 1.0001); i, j = r.astype(int), c.astype(int); f, g = (r - i)[:, None, None].astype("f4"), (c - j)[None, :, None].astype("f4"); a = A[i] * (1 - f) + A[i + 1] * f; return a[:, j] * (1 - g) + a[:, j + 1] * g
def again(*a):   # (the reader dies when the machine is short of memory for a moment)
    for k in range(20):
        try: return read(*a)
        except subprocess.CalledProcessError: time.sleep(3 + 3 * k)
    return read(*a)
class Pieces:   # the scan's pieces that some places need, unpacked once
    def __init__(s, d, P):
        s.sh = json.load(open(d + "/zarr.json"))["shape"]; K = np.unique(np.concatenate([np.floor((P + o) / 64).astype(int) for o in (-1, 2)] + [np.floor((P + np.array(o)) / 64).astype(int) for o in ((2, -1, -1), (-1, 2, -1), (-1, -1, 2), (2, 2, -1), (2, -1, 2), (-1, 2, 2))]), axis=0); K = K[[os.path.exists(d + "/c/%d/%d/%d" % tuple(k)) for k in K]]; s.lo = K.min(0) - 1; s.lut = np.zeros(K.max(0) - s.lo + 3, "i4"); s.v = np.zeros((len(K) + 1, 64, 64, 64), "u1"); s.lut[tuple((K - s.lo).T)] = np.arange(1, len(K) + 1); by = {}
        for i, k in enumerate(K): by.setdefault(tuple(k // 4), []).append((i + 1, k % 4))
        for b, L in by.items():
            o = np.array(b) * 256; n = np.minimum(256, np.array(s.sh) - o); V = np.zeros((256,) * 3, "u1"); V[:n[0], :n[1], :n[2]] = again(d, *map(int, o), *map(int, n))
            for i, q in L: q = q * 64; s.v[i] = V[q[0]:q[0] + 64, q[1]:q[1] + 64, q[2]:q[2] + 64]
    def at(s, P):   # trilinear
        q = np.floor(P); f = (P - q).astype("f4"); q = q.astype("i4") - s.lo.astype("i4") * 64; o = np.zeros(len(P), "f4"); m = np.array(s.lut.shape) * 64 - 2; q = np.clip(q, 0, m)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1): z, y, x = q[:, 0] + a, q[:, 1] + b, q[:, 2] + c; o += s.v[s.lut[z >> 6, y >> 6, x >> 6], z & 63, y & 63, x & 63] * (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
        return o
def span(e): h, _, c = e[1:].partition("+"); h = float(h); return (np.arange(-h, h + .1, 1.5) + float(c or 0)).tolist()
def back(V, P, N, k):   # the back face of the sheet at the strip's own places, voxels outwards from the strip
    from scipy.ndimage import gaussian_filter as gf; m = gf(k.astype("f4"), 2) + 1e-3; G = []
    for d in range(17): o = np.zeros(k.shape, "f4"); o[k] = V.at(P[k] + N[k] * d); G.append(gf(o, 2) / m)
    G = np.stack(G); thr = (np.median(G[:2, k]) + np.percentile(G[:, k], 3)) / 2; u = (G[4:] < thr) & (G[3:-1] >= thr); i = u.argmax(0); f = i + 3 + np.take_along_axis((G[3:-1] - thr) / np.maximum(G[3:-1] - G[4:], 1e-3), i[None], 0)[0]; h = u.any(0) & k; q = gf(h.astype("f4"), 4); return (gf(np.where(h, f, 0), 4) + 8 * 1e-3) / (q + 1e-3), h[k].mean(), thr
if __name__ == "__main__":
    D, c0, c1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); E = sys.argv[4:]; B = [e for e in E if e[0] == "b"]; U = [e for e in E if e[0] in "vn"]; VD = np.load(D + "/vdepth.npy") if U else None; X = np.load(D + "/ground.npz")["X"]; h, w = X.shape[:2]; H, W = h * S, w * S; F = {}
    for e in E: f = f"{D}/pic{e}.u8"; F[e] = np.memmap(f, "u1", "r+" if os.path.exists(f) else "w+", shape=(H, W))
    N = normals(X)
    for c in range(c0, c1, 256):
        n = min(256, c1 - c); P = X[:, max(c - 1, 0):c + n + 2]; q = N[:, max(c - 1, 0):c + n + 2]; k = np.isfinite(P[..., 0]); m = [float(e) for e in E if e[0] not in "bvnz"] + ([0, 5, 11, 16] if B or U else []) + [v for e in E if e[0] == "z" for v in span(e)[::2]]; V = Pieces(os.environ.get("FLAT_CT", D + "/ct"), np.concatenate([P[k] + q[k] * e for e in m]))
        if B: f, sh, thr = back(V, P, q, k); f = f[..., None].astype("f4"); print(f"back face found on {sh:.2f}, under grey {thr:.0f}; at {np.percentile(f[k], [5, 50, 95]).round(1)} voxels")
        for r in range(0, H, 1024):
            p = fine(X, r, c * S, 1024, n * S).reshape(-1, 3); g = fine(N, r, c * S, 1024, n * S).reshape(-1, 3); t = fine(f, r, (c - max(c - 1, 0)) * S, 1024, n * S).reshape(-1, 1) if B else None; z = fine(VD[..., None].astype("f4"), r, c * S, 1024, n * S).reshape(-1, 1) if U else None; ok = np.isfinite(p[:, 0])
            for e in E: o = np.zeros(len(p), "f4"); o[ok] = np.mean([V.at(p[ok] + g[ok] * d) for d in ([z[ok] + v for v in (-1.5, 0, 1.5)] if e == "va" else [z[ok] + v for v in span(e)] if e[0] == "n" else span(e) if e[0] == "z" else [z[ok] + float(e[1:]) if e[0] == "v" else t[ok] - float(e[1:]) if e[0] == "b" else float(e)])], axis=0); F[e][r:r + 1024, c * S:(c + n) * S] = np.clip(np.rint(o), 0, 255).reshape(-1, n * S)
        print(c + n, len(V.v) - 1, "pieces, grey", *[f"{e}: {np.asarray(F[e][::9, c * S:(c + n) * S:9]).mean():.1f}" for e in E], flush=True)
