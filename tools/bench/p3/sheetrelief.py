"""sheetrelief.py HOME J K [NT]: the shape of a packed slab's patches beyond their planes (surfmap.py lays planes; neighbouring sheets in a crumpled place then run through each other): J/K.rel.npy, for each patch of J/K.geo.npz at 4 x 4 points of its plane (-6 -2 2 6 cells along basis()) how far along its normal the phase goes through 0, in 1/32 cells (int8; a patch with fewer than 6 sure points: 0), and J/K.spc.npy: how far apart the sheets lie there by the phase's steepness, in 1/8 cells (uint8; 0 not known). A window of planes at a time: 3 GB. HOME/K.dphi.zst or K.pphi.zst (phasepack.py)"""
import sys, os, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ThreadPoolExecutor
AT = np.array([-6., -2., 2., 6.], "f4"); EX = np.exp(2j * np.pi * np.arange(-128, 128) / 254).astype("c8")
def basis(n):   # two axes in the plane across n
    a = np.zeros_like(n); s = abs(n[:, 0]) < .9; a[s, 0] = 1; a[~s, 1] = 1; e = a - np.einsum("ij,ij->i", a, n)[:, None] * n; e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9); return e, np.cross(n, e)
def relief(rel, a, b):   # height at a, b (cells along the axes) of patches' reliefs rel (n 4 4): between the points, level beyond them
    a, b = np.clip((a + 6) / 4, 0, 3), np.clip((b + 6) / 4, 0, 3); i, j = np.minimum(a.astype(int), 2), np.minimum(b.astype(int), 2); f, g = a - i, b - j; k = np.arange(len(a)); return ((1 - f) * ((1 - g) * rel[k, i, j] + g * rel[k, i, j + 1]) + f * ((1 - g) * rel[k, i + 1, j] + g * rel[k, i + 1, j + 1])) / 32.
if __name__ == "__main__":
    AV, sys.argv = sys.argv, sys.argv[:1]; import joinslabs as J
    H, D, k = AV[1], AV[2], int(AV[3]); TP = ThreadPoolExecutor(int(AV[4]) if len(AV) > 4 else 8); _, y, ny, x, nx = J.T[k]; h = (J.NZ, ny // 2, nx // 2); pl = h[1] * h[2]; G = np.load(f"{D}/{k}.geo.npz"); c = G["c"] - np.array([J.T[k][0] / 2, y / 2, x / 2], "f4"); v = G["v"]; L = np.linalg.norm(v, axis=1); n = (v / np.maximum(L, 1e-9)[:, None]).astype("f4"); ok = L > 0; out = np.zeros((len(c), 4, 4), "i1"); spc = np.zeros(len(c), "u1"); good = 0
    whole = os.path.exists(f"{H}/{k}.dphi.zst"); src = [subprocess.Popen(["zstd", "-q", "-d", "-c", f"{H}/{k}.{e}.zst"], stdout=subprocess.PIPE, bufsize=1 << 22) for e in ("lab.u8", "dphi" if whole else "pphi")]; W = {}; last = [np.zeros(pl, "u1")]
    def plane(z):   # -128: nothing known
        l = np.frombuffer(src[0].stdout.read(pl), "u1").reshape(h[1:]) > 0; d = np.frombuffer(src[1].stdout.read(pl), "u1")
        if not whole: d = last[0] = d + last[0]
        return np.where(l, np.cumsum(d.astype("i1").reshape(h[1:]), axis=1, dtype="i1"), -128).astype("i1")
    def wave(V, z0, P):   # the phase as a wave at P (cells): between the eight cells round it
        q = P - .5; i = np.floor(q).astype("i4"); f = q - i; i[:, 0] -= z0; r = np.zeros(len(P), "c8")
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1): u = np.clip(i[:, 0] + dz, 0, V.shape[0] - 1), np.clip(i[:, 1] + dy, 0, h[1] - 1), np.clip(i[:, 2] + dx, 0, h[2] - 1); s = V[u]; r += (abs(1 - dz - f[:, 0]) * abs(1 - dy - f[:, 1]) * abs(1 - dx - f[:, 2])) * np.where(s == -128, 0, EX[s.astype("i2") + 128])
        return r
    def lot(a):
        V, z0, i = a; e1, e2 = basis(n[i]); g = np.stack(np.meshgrid(AT, AT, indexing="ij"), -1).reshape(-1, 2); P = (c[i][:, None] + g[None, :, :1] * e1[:, None] + g[None, :, 1:] * e2[:, None]).reshape(-1, 3); N = np.repeat(n[i], 16, axis=0); f0, fu, fd = wave(V, z0, P), wave(V, z0, P + N), wave(V, z0, P - N); r = np.angle(fu * fd.conj()) / 2; ok_ = (r > .3) & (r < 2.1) & (abs(f0) > .3); q = np.where(ok_, r, np.nan).reshape(-1, 16); q[(~np.isnan(q)).sum(1) < 4] = 9; spc[i] = np.rint(16 * np.pi / np.nanmedian(q, 1)) * (q[:, 0] != 9); r = np.maximum(r, .3); s = np.clip(-np.angle(f0) / r, -3.5, 3.5)
        for _ in range(2): f = wave(V, z0, P + s[:, None] * N); e = np.angle(f); s = np.clip(s - np.clip(e / r, -1, 1), -3.9, 3.9)
        ok_ &= (abs(e) < .5) & (abs(f) > .3); s, ok_ = s.reshape(-1, 16), ok_.reshape(-1, 16); m = ok_.sum(1); s = np.where(ok_, s, ((s * ok_).sum(1) / np.maximum(m, 1))[:, None]); s[m < 6] = 0; out[i] = np.rint(s * 32).astype("i1").reshape(-1, 4, 4); return (m >= 6).sum()
    top = -1; bz = (c[:, 0] // 16).astype(int)
    for b in range(-(-h[0] // 16)):
        lo, hi = max(b * 16 - 12, 0), min(b * 16 + 28, h[0])
        while top < hi - 1: top += 1; W[top] = plane(top)
        for z in [z for z in W if z < lo]: del W[z]
        i = np.nonzero(ok & (bz == b))[0]
        if len(i): V = np.stack([W[z] for z in range(lo, hi)]); good += sum(TP.map(lot, [(V, lo, q) for q in np.array_split(i, max(1, len(i) // 8000))]))
    np.save(f"{D}/tmpr{k}.npy", spc); os.replace(f"{D}/tmpr{k}.npy", f"{D}/{k}.spc.npy"); np.save(f"{D}/tmpr{k}.npy", out); os.replace(f"{D}/tmpr{k}.npy", f"{D}/{k}.rel.npy"); a = abs(out[ok].astype("f4")) / 32; print(f"slab {k}: {ok.sum()} patches, {good / max(ok.sum(), 1):.3f} with a shape of their own; off the plane, cells: median {np.median(a):.2f}, 90 % {np.quantile(a, .9):.2f}, 99 % {np.quantile(a, .99):.2f}; sheets apart, cells: 10 50 90 % {np.percentile(spc[spc > 0] / 8, [10, 50, 90]).round(1)}", flush=True)
