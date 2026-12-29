# reach.py NET.nwc ..: how much of what goes into the net's first conv comes from the 2.4 um view: the weights of `in` on the picture's 8 maps and on the view's 32, and the same times the spread each map brings (the picture's is 1; a view map is silu(g z + c), z normal)
import struct, subprocess, sys, numpy as np
def load(p):
    b = open(p, "rb").read()
    if b[:8] == b"NWCKPTZ1": n, st = struct.unpack("<QI", b[8:20]); r = subprocess.run(["zstd", "-dc"], input=b[20:], capture_output=True).stdout; assert len(r) == n; m = n // 4; a = np.frombuffer(r, "u1"); b = a[:4 * m].reshape(4, m).T.tobytes() + a[4 * m:].tobytes()
    v, c = struct.unpack("<II", b[8:16]); o = 16; T = {}
    for _ in range(c):
        l, = struct.unpack("<I", b[o:o + 4]); nm = b[o + 4:o + 4 + l].decode(); o += 4 + l; dt, rk = struct.unpack("<II", b[o:o + 8]); o += 8; sh = struct.unpack(f"<{rk}q", b[o:o + 8 * rk]); o += 8 * rk; k = int(np.prod(sh)); assert dt == 0, dt; T[nm] = np.frombuffer(b, "<f4", k, o).reshape(sh); o += 4 * k
    return T
z = np.random.default_rng(0).normal(size=200000); silu = lambda x: x / (1 + np.exp(-x))
for p in sys.argv[1:]:
    T = load(p); w = T["in.w"]; pre = "ema." if "ema.in.w" in T and 0 else ""; w = T[pre + "in.w"]; f = np.sqrt((w[:, 8:] ** 2).sum((0, 2, 3, 4))) if w.shape[1] > 8 else np.zeros(0); q = np.sqrt((w[:, :8] ** 2).sum((0, 2, 3, 4)))
    if not len(f): print(p, "no view", w.shape); continue
    g, c = (T.get(pre + "fine3n" + s) for s in (".g", ".c")); sd = np.array([silu(a * z + b).std() for a, b in zip(g.ravel(), c.ravel())]) if g is not None else np.ones(len(f))
    print(p.split("/")[-2], w.shape, f"weights, root of the sum of squares: picture {np.sqrt((q ** 2).sum()):.2f}, view {np.sqrt((f ** 2).sum()):.2f}; with each map's spread: picture {np.sqrt((q ** 2).sum()):.2f}, view {np.sqrt(((f * sd) ** 2).sum()):.2f}; the view's maps by share, largest first: {np.round(np.sort((f * sd) ** 2)[::-1][:6] / ((f * sd) ** 2).sum(), 2)}; spreads {sd.min():.2f} to {sd.max():.2f}")
