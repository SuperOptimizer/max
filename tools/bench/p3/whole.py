"""whole.py FITDIR UMB SHEETDIR OUT JOINED...: PHercParis3's joined unroll by the measures of docs/wsm.md: (1) turns lost and added against the ufsm density in 45-voxel windows at 24 heights, apart where ufsm's own phase vector is under .2; (2) pairs on the published sheets
(not independent: they gave the centre line; ONLY=pairs: this alone). UW: the uw binary; UW_GRID as the solve's. FIT planes sp t1 t2 t5 pc ps of the public fit field, comparison only."""
import sys, os, glob, mmap, subprocess, re, numpy as np
fit, umb, shd, out = sys.argv[1:5]; J = sys.argv[5:]; Z0, NZ, NT, NR = map(int, os.environ["UW_GRID"].split()); UW = os.environ["UW"]; TAU = 2 * np.pi; U = np.loadtxt(umb); r = 3. * np.arange(NR); rng = np.random.default_rng(1); src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "slab.py")).read()
F = np.frombuffer(mmap.mmap(-1, 4 * NZ * NT * NR), "f4").reshape(NZ, NT, NR)   # the whole field, in memory
B = []
for p in J:
    f = open(p, "rb"); h = f.readline().split(); B.append((p, *map(int, h[1:]), f.tell()))
def fill(n):
    p, z, nz, nt, sg, o = B[n]; i0 = (z - Z0) // 8; lo = 0 if n == 0 else (i0 + (B[n - 1][1] - Z0) // 8 + B[n - 1][2]) // 2; hi = i0 + nz if n + 1 == len(B) else ((B[n + 1][1] - Z0) // 8 + i0 + nz) // 2; G = F
    R = np.fromfile(p, "i8", nz * nt + 1, offset=o); m = R[-1]; rad = np.fromfile(p, "f4", m, offset=o + 8 * len(R)); no = np.fromfile(p, "i4", m, offset=o + 8 * len(R) + 4 * m).astype("f4")
    for q in range(lo, hi):
        for t in range(nt):
            u, v = R[(q - i0) * nt + t], R[(q - i0) * nt + t + 1]
            if q < i0 or v - u < 2: G[q, t] = np.nan; continue
            x, y = rad[u:v], no[u:v]; g = np.interp(r, x, y); G[q, t] = np.where(r < x[0], y[0] - (x[0] - r) / 3 * .12, np.where(r > x[-1], y[-1] + (r - x[-1]) / 3 * .12, g)) + sg * t / nt
K = {os.fork() if False else None}; pids = []
for w in range(min(len(B), 37)):
    pid = os.fork()
    if pid == 0:
        F.flags.writeable or F.setflags(write=True); fill(w); os._exit(0)
    pids.append(pid)
for p in pids:
    if os.waitpid(p, 0)[1]: sys.exit("a block failed")
print("field in memory", flush=True)
cen = lambda z: (np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2]))
if os.environ.get('ONLY') != 'pairs':
    cen = lambda z: (np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])); th = TAU * np.arange(NT) / NT; c, s = np.cos(th)[:, None], np.sin(th)[:, None]; rows = np.rint(np.linspace(0, NZ - 1, 26)[1:-1]).astype(int); A = []; per = []
    for q in rows:
        z = Z0 + 8 * int(q); P = {}
        for k in ("sp", "t1", "t2", "t5", "pc", "ps"): subprocess.run([UW, "box", f"{fit}/{k}", str(z // 2), "0", "0", "1", "5301", "5301", out + ".box"], check=True, stdout=subprocess.DEVNULL); P[k] = np.fromfile(out + ".box", np.uint8).reshape(5301, 5301)
        cy, cx = cen(z); y = np.rint((cy + r * s) / 2).astype(int); x = np.rint((cx + r * c) / 2).astype(int); ok = (y >= 0) & (x >= 0) & (y < 5301) & (x < 5301); y, x = y.clip(0, 5300), x.clip(0, 5300); g = lambda k: P[k][y, x] / np.float32(255); sp = P["sp"][y, x].astype("f4")
        ref = np.where(ok & (sp > 0), 4 / np.maximum(sp, 1) * np.sqrt(np.clip(s * s * g("t1") + c * c * g("t2") + 2 * c * s * (g("t5") - .5), 0, 1)), np.nan); vec = np.hypot(P["pc"][y, x] - 128., P["ps"][y, x] - 128.) / 127; W = 15; n = (NR - 35) // W
        win = lambda D, how: how(D[:, 34:34 + n * W].reshape(NT, n, W), 2); T0 = 3 * win(ref[:, :-1], np.sum); T = win(np.diff(F[q].astype("f8"), axis=1), np.sum); V = win(vec[:, :-1], np.mean); rr = np.broadcast_to(3. * (34 + W * (np.arange(n) + .5)), T.shape); m = np.isfinite(T0) & (T0 > .5) & (rr > 100) & (rr < 5400)
        A.append(np.stack([np.where(np.isfinite(T), T, 0)[m] / T0[m], V[m], rr[m], np.isfinite(T)[m], np.full(m.sum(), z), T0[m]])); a = A[-1]; print(f"  z {z}: {m.sum()} windows, lost {(a[0] < .75).mean():.3f} added {(a[0] > 1.25).mean():.3f}; vector over .2: {(a[1] >= .2).mean():.3f} of them, lost {(a[0][a[1] >= .2] < .75).mean():.3f} added {(a[0][a[1] >= .2] > 1.25).mean():.3f}", flush=True)
    os.remove(out + ".box"); hs = A; A = np.concatenate(A, 1); np.savez_compressed(out + ".npz", A=A.astype("f4"), rows=rows)
    def line(nm, k):
        v = [(a[0][k(a)] < .75).mean() for a in hs if k(a).sum() > 50]; u = [(a[0][k(a)] > 1.25).mean() for a in hs if k(a).sum() > 50]; m = k(A); print(f"{nm}: share {m.mean():.3f}, p50 {np.median(A[0][m]):.3f}, lost {(A[0][m] < .75).mean():.3f} +- {np.std(v) / len(v) ** .5:.3f}, added {(A[0][m] > 1.25).mean():.3f} +- {np.std(u) / len(u) ** .5:.3f}, no surface {1 - A[3][m].mean():.3f}", flush=True)
    line("all windows", lambda a: a[0] > -9); line("vector under .2", lambda a: a[1] < .2); line("vector .2 and over", lambda a: a[1] >= .2); line("vector .35 and over", lambda a: a[1] >= .35)
    for a, b in ((100, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 3000), (3000, 3500), (3500, 5400)): 
        if ((A[2] >= a) & (A[2] < b)).sum() > 1000: line(f"radius {a} - {b}", lambda x: (x[2] >= a) & (x[2] < b))
# pairs on one published sheet: slab.py's own code, on this field
R0, R1, SENSE, za = 100, 5400, -1, Z0; import struct, zlib; FS = {"joined": F}; norm = "-"; NZ, NT, NR = F.shape; code = src[src.index("def load(p)"):src.index("    if norm !=")].replace("F = np.array(F); ", ""); exec(code)
