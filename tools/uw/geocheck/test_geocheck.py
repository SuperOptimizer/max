"""test_geocheck.py BIN DIR: the geometry check on made-up scrolls: a perfect spiral of 14 turns, wavy, leaning, with nested real folds that hang over, must give no fault at all; then each kind of fault is put in by hand, many times over, and at least 95 % of the places must be found"""
import sys, os, subprocess, numpy as np
B, D = sys.argv[1:3]; H = 256; PITCH = 24.; R0 = 120.; TURNS = 14; K = dict(OUT=1, LONG=2, SHORT=4, NEEDLE=8, DOUBLE=16, CREASE=32, RADIUS=64, ZIGZAG=128, CUT=256, CLOSE=512, PRESSED=1024, ORDER=2048, SIDE=4096, LEFT=8192, CORE=1 << 14)
TB, TM = 6., 12.
def spiral(noise=0., seed=0, fold=True):
    t = np.linspace(0, TURNS * 2 * np.pi, 4000000); r = R0 + PITCH * t / 2 / np.pi; a = 1.8 + .9 * np.sin(1 * t + 1); q = r + a * np.sin(3 * t) * np.minimum((r - R0) / 60, 1); th = t.copy()
    if fold:   # a bump of the whole stack at one side, then all sheared round: some sheets hang over, nested in each other
        d = (t % (2 * np.pi)) - np.pi; e = np.exp(-(d / .2) ** 2) * np.clip((r - 230) / 60, 0, 1) * np.clip((460 - r) / 40, 0, 1); q = q - 26 * e * np.sin(d / .2 * 1.7); th = t + 1.9 * (q - 330) / 330 * np.clip((q - 190) / 60, 0, 1)
    y, x = q * np.sin(th), q * np.cos(th); s = np.r_[0, np.cumsum(np.hypot(np.diff(y), np.diff(x)))]; u = np.arange(0, s[-1], 8.); y, x = np.interp(u, s, y), np.interp(u, s, x); z = 100 + 8. * np.arange(H)
    P = np.stack([np.repeat(z[:, None], len(u), 1), y[None] + 700 + .04 * z[:, None], x[None] + 720 - .03 * z[:, None]], -1); C = np.stack([700 + .04 * np.arange(H * 8 + 400), 720 - .03 * np.arange(H * 8 + 400)], -1)
    return P + np.random.default_rng(seed).normal(0, noise, P.shape) if noise else P, C
def run(P, G, C, nm):
    d = f"{D}/{nm}"; os.makedirs(d, exist_ok=True); h, w = G.shape; open(d + "/dim.txt", "w").write(f"{h} {w} 0\n"); q = np.rint(P * 16).astype("<i4"); q[G == 0] = 0; q.tofile(d + "/xyz.i4"); G.astype("u1").tofile(d + "/g.u8"); C.astype("f4").tofile(d + "/core.f4")
    np.tile(np.float32([TB, TM]), (-(-h // 64) * -(-w // 64), 1)).tofile(d + "/thick.f4"); r = subprocess.run([B, d, os.environ.get("NT", "8")], capture_output=True, text=True); assert not r.returncode, r.stderr; return np.fromfile(d + "/imp.u32", "u4").reshape(h, w), np.fromfile(d + "/turn.f4", "f4").reshape(h, w), np.fromfile(d + "/left.f4", "f4").reshape(-1, 7), r.stdout
def count(F): return {k: int((F & b > 0).sum()) for k, b in K.items() if (F & b).any()}
def normals(P): a, b = np.gradient(P, axis=1), np.gradient(P, axis=0); n = np.cross(a, b); return n / np.linalg.norm(n, axis=-1, keepdims=True)
def flattest():   # a flattening that sways and stretches a little has no fold; 40 small folds and 6 bits laid on their neighbours are all found
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import geocheck as Q; P, C = spiral(fold=False); h, w = P.shape[:2]; d = D + "/flat"; os.makedirs(d, exist_ok=True); open(d + "/dim.txt", "w").write(f"{h} {w} 0\n"); np.rint(P * 16).astype("<i4").tofile(d + "/xyz.i4"); G = np.full((h, w), 3, "u1"); G.tofile(d + "/g.u8"); v, u = np.mgrid[:h, :w].astype("f8"); U = np.stack([u + 3 * np.sin(v / 40) + 2 * np.sin(u / 60), v + 2 * np.sin(u / 90)], -1); run = lambda: (U.astype("<f4").tofile(d + "/uv.f4"), Q.flat(d, d + "/uv.f4"), np.array(Q.layer(d, "flip.u8")))[-1]; c = int(run().sum()); rng = np.random.default_rng(4); q = [(int(v), int(u)) for v in range(24, 230, 50) for u in range(100, w // 2, (w // 2 - 100) // 8 + 1)][:40]
    for v, u in q: U[v - 2:v + 3, u - 2:u + 3, 0] = U[v - 2:v + 3, u - 2:u + 3, 0][:, ::-1].copy()
    p = [(int(v), int(u)) for v in (60, 190) for u in range(w // 2 + 150, w - 200, 450)][:6]
    for v, u in p: U[v - 21:v + 22, u - 21:u + 22] = np.nan; U[v - 20:v + 21, u - 20:u + 21] = np.stack(np.meshgrid(np.arange(u - 20, u + 21) + 45.3, np.arange(v - 20, v + 21) + .2), -1)
    F = run(); a = [bool(F[v - 3:v + 4, u - 3:u + 4].any()) for v, u in q]; b = [float(F[v - 15:v + 16, u + 0:u + 16].mean()) for v, u in p]; m = np.ones((h, w), bool)
    for v, u in q: m[v - 5:v + 6, u - 5:u + 6] = False
    for v, u in p: m[v - 26:v + 27, u - 26:u + 76] = False
    e = int((F.astype(bool) & m).sum()); print(f"FLIP: clean {c}; {len(q)} folds, {np.mean(a):.3f} found; {len(p)} overlaps, shares marked {np.round(b, 2).tolist()}; {e} nodes marked elsewhere"); return c == 0 and np.mean(a) >= .95 and min(b) > .9 and e == 0
def ragged():   # the first rows full of slips, some past the core on its wrong side, and the core line outside the innermost turns for a stretch: neither may reach the turns' order elsewhere
    P, C = spiral(noise=.2, fold=False); P0 = P.copy(); h, w = P.shape[:2]; G = np.full((h, w), 3, "u1"); rng = np.random.default_rng(3); C = C.copy(); z = np.arange(len(C)); C[:, 1] += 175 * np.clip((z - 700) / 200, 0, 1) * np.clip((1600 - z) / 200, 0, 1); O = normals(P0)
    for _ in range(60): u, n = int(rng.integers(100, w - 100)), int(rng.integers(5, 60)); v = int(rng.integers(0, 5)); P[v, u:u + n] += O[v, u:u + n] * PITCH * rng.choice([-1, 1]); G[v, u:u + n] = rng.integers(1, 4); G[v:v + 3, u + n:u + n + 9] = 0
    for u in (900, 1500, 2300):   # the first two rows take the short way past the core on its wrong side, half a turn on: one whole turn lost, by small sound steps
        c = P0[0, u, 1:] - (700, 720); m = u + int(np.argmin(np.linalg.norm(P0[0, u:u + 400, 1:] - (700, 720) + c, axis=1))); s = np.linspace(-1, 1, m - u + 1)[:, None]; a, b = P0[0, u, 1:], P0[0, m, 1:]; n = np.array([-c[1], c[0]]) / np.linalg.norm(c); n = n * (1 if ((P0[0, (u + m) // 2, 1:] - (700, 720)) * n).sum() < 0 else -1); P[:2, u:m + 1, 1:] = (a + b) / 2 + (b - a) / 2 * s + n * 40 * (1 - s ** 2)
    F, T, L, out = run(P, G, C, "ragged"); q = F[12:-1] & (K["ORDER"] | K["SIDE"] | K["CLOSE"] | K["DOUBLE"]); core = F[12:-1] & K["CORE"] > 0; st = np.diff(T[12:], axis=1); far = np.hypot(P0[12:, :, 1] - 700 - .04 * P0[12:, :, 0], P0[12:, :, 2] - 720 + .03 * P0[12:, :, 0]) > 175 + 2 * PITCH
    jump = int((np.abs(st)[far[:, 1:] & far[:, :-1]] > .1).sum()); left = int((L[:, 0] > P0[12, 0, 0]).sum()); print(f"RAGGED: marked below the ragged rows {int((q > 0).sum())}, steps in the turn number {jump}, turns left out {left}, not judged (innermost turn) {core.mean():.3f} of the nodes", flush=True); return not (q > 0).any() and not jump and not left
def torn():   # real folds with ground cut out, as a careful mend leaves them: the way back wholly gone, half gone in stripes, or the way out before it: nothing is out of order or the wrong way round
    P, C = spiral(noise=.2); h, w = P.shape[:2]; th = np.unwrap(np.arctan2(P[..., 1] - 700 - .04 * P[..., 0], P[..., 2] - 720 + .03 * P[..., 0]), axis=1); go = np.gradient(np.apply_along_axis(lambda q: np.convolve(q, np.ones(3) / 3, "same"), 1, th), axis=1); back = go < 0; good = True; u = np.arange(w)
    near = lambda m, a, b: np.stack([np.convolve(q, np.r_[np.ones(b), 0, np.zeros(a)] if a else np.ones(b), "same") > 0 for q in m.astype(float)])
    for nm, cut in (("way back gone", back), ("way back in stripes", back & (((u // 5)[None] + np.arange(h)[:, None] // 40) % 2 == 0)), ("the bend gone", near(back, 0, 9) & ~back), ("half the turns gone at the folds", near(back, 0, 25) & ((th / 2 / np.pi).astype(int) % 2 == 0))):
        G = np.where(cut, 0, 3).astype("u1"); F, T, L, out = run(P, G, C, "torn"); b = {k: int((F[:-1] & K[k] > 0).sum()) for k in ("ORDER", "SIDE")}; print(f"TORN {nm}: {int(cut.sum())} nodes cut out, marked {b}", flush=True); good &= not any(b.values())
    return good
def mirrored():   # a block of the scroll laid the wrong way round: in a sector of the angle, on some rows, every turn's columns run backwards; whole, and with every second turn missing in it. The marks must cover it and nothing else
    P0, C = spiral(noise=.2); h, w = P0.shape[:2]; th = np.unwrap(np.arctan2(P0[..., 1] - 700 - .04 * P0[..., 0], P0[..., 2] - 720 + .03 * P0[..., 0]), axis=1) / 2 / np.pi; m = th[h // 2]; m = m if m[-1] > m[0] else -m; good = True; lo, hi = h // 3, 2 * h // 3
    for nm, thin in (("whole", 0), ("every second turn missing", 2), ("two of three turns missing", 3)):
        P = P0.copy(); G = np.full((h, w), 3, "u1"); M = np.zeros((h, w), bool)
        for n in range(int(m.min()) + 3, int(m.max())):
            c = np.nonzero((m >= n + .30) & (m <= n + .52))[0]
            if len(c) < 9: continue
            a, b = c[0], c[-1] + 1; P[lo:hi, a:b] = P0[lo:hi, a:b][:, ::-1]; M[lo:hi, a:b] = True
            if thin and n % thin: G[lo:hi, a:b] = 0
        M &= G > 0; F, T, L, out = run(P, G, C, "mirror"); s = F & K["SIDE"] > 0; inn = M & np.roll(M, 3, 1) & np.roll(M, -3, 1) & np.roll(M, 2, 0) & np.roll(M, -2, 0) & (F & K["CORE"] == 0); near = M | np.roll(M, 2, 1) | np.roll(M, -2, 1) | np.roll(M, -1, 0); out_ = int((s & ~near).sum()); cov = s[inn].mean(); print(f"MIRRORED {nm}: {int(inn.sum())} nodes, marked {cov:.3f} of them, sound nodes marked {out_}", flush=True); good &= cov >= .95 and out_ == 0
    return good
def scantest():   # against a made-up scan of the plain spiral: sheets 11 voxels thick behind the written face, 13 of air
    import ctypes; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import geocheck as Q; L = Q.lib(); P0, C = spiral(noise=.2, fold=False); h, w = P0.shape[:2]; d = D + "/scan"; os.makedirs(d, exist_ok=True); sh = [1152, 768, 768]; rng = np.random.default_rng(9)
    y, x = np.meshgrid(np.arange(sh[1]) * 2. + .5, np.arange(sh[2]) * 2. + .5, indexing="ij"); V = np.zeros(sh, "u1"); from scipy import ndimage as nd; weave = lambda n: (lambda q: 14 * q / q.std())(nd.gaussian_filter1d(rng.normal(size=n), 1.2)); FZ, FA = weave(sh[0]), weave(200000); SHELL = R0 + PITCH * (TURNS + 1.5)   # the papyrus is a weave of grey, sd 14 each way; round the scroll an even case
    for z in range(sh[0]): zf = 2 * z + .5; dy, dx = y - 700 - .04 * zf, x - 720 + .03 * zf; r = np.hypot(dy, dx); t = np.arctan2(dy, dx) % (2 * np.pi); f = r - R0 - PITCH * t / 2 / np.pi; k = np.floor((f + 4) / PITCH); T = t + k * 2 * np.pi; a = (1.8 + .9 * np.sin(T + 1)) * np.sin(3 * T) * np.clip((PITCH * T / 2 / np.pi) / 60, 0, 1); q = f - k * PITCH - a; e = np.clip(np.minimum(q, 11 - q) / 2 + .5, 0, 1) * (k >= 0) * (k < TURNS); e2 = np.clip(np.minimum(r - SHELL, SHELL + 14 - r) / 2 + .5, 0, 1); V[z] = np.clip(60 + e * (80 + FZ[z] + FA[(r * T / 2).astype(int).clip(0, 199999)]) + 75 * e2 + rng.normal(0, 6, e.shape), 1, 255)
    def look(P, G):
        q = np.rint(P * 16).astype("<i4"); q[G == 0] = 0; open(d + "/dim.txt", "w").write(f"{h} {w} 0\n"); q.tofile(d + "/xyz.i4"); G.tofile(d + "/g.u8"); C.astype("<f4").tofile(d + "/core.f4"); X, G_ = Q.layer(d, "xyz.i4", "<i4", (3,)), Q.layer(d, "g.u8"); O = {e: Q.layer(d, e + "." + ("i8" if t == "i1" else "u8"), t, (), "w+") for e, t in Q.SC.items()}; cnt = np.zeros([a // 128 for a in sh], "i8"); p = lambda a: a.ctypes.data; s = np.array(sh, "i8")
        L.sc_init(h, w, p(X), p(G_), p(s), *(p(O[e]) for e in ("sct", "coh", "tilt", "sthick", "smax", "su", "sv")), p(cnt)); L.sc_grey(88., 100., None, 0, 512, None, 0); n = cnt.shape; ch = {}
        for z in range(n[0]):
            K = (ctypes.c_void_p * (3 * n[1] * n[2]))()
            for j, k in enumerate((z - 1, z, z + 1)):
                if 0 <= k < n[0]:
                    for a in np.ndindex(n[1:]): c = ch.setdefault((k, *a), np.ascontiguousarray(V[k * 128:k * 128 + 128, a[0] * 128:a[0] * 128 + 128, a[1] * 128:a[1] * 128 + 128])); K[(j * n[1] + a[0]) * n[2] + a[1]] = c.ctypes.data
            o = np.zeros(2, "i8"); L.sc_layer(K, z, 8, p(o))
        import json; json.dump(dict(nothing=88., half=100.), open(d + "/scan.json", "w")); open(d + "/strip.json", "w").write('{"um": 9.362}'); t = Q.thick(d); return Q.matter(d) | Q.case(d), t
    ok = True; G = np.full((h, w), 3, "u1"); F, t = look(P0, G); c = {k: int((F & Q.bits(k) != 0).sum()) for k in ("NOPAP", "TILT", "SLANT", "CASE")}; print("SCAN clean:", c, "; thickness put in 11, found", t["middle"], "; 5 % under", t["bound"]); ok &= not any(c.values()) and abs(t["middle"] - 11) < 1
    N = normals(P0); O = N * np.sign(np.median(np.einsum("ijk,ijk->ij", N[:, :, 1:], P0[:, :, 1:] - np.stack([700 + .04 * P0[..., 0], 720 - .03 * P0[..., 0]], -1)))); vv, uu = np.mgrid[-24:25, -24:25]; hat = lambda k, a, b: np.clip((b - np.abs(k)) / (b - a), 0, 1)
    for kind in ("NOPAP", "TILT", "SLANT"):
        P = P0.copy(); q = []
        for _ in range(20000):
            v, u = int(rng.integers(26, h - 26)), int(rng.integers(int(.15 * w), int(.85 * w)))
            if all(abs(v - a) > 52 or abs(u - b) > 52 for a, b in q): q.append((v, u))
            if len(q) == 60: break
        for v, u in q:
            s = (slice(v - 24, v + 25), slice(u - 24, u + 25)); k = np.clip(uu + 7, 0, 14) / 14.; b = dict(NOPAP=-6.5 * hat(vv, 9, 20) * hat(uu, 9, 20), TILT=12. * np.clip(np.abs((uu + 100) % 6 - 3) - .5, 0, 2) * (np.abs(vv) < 9) * (np.abs(uu) < 9), SLANT=PITCH * 1.05 * (k * (uu < 8) + hat(uu, 8, 22) * (uu >= 8)) * hat(vv, 16, 24))[kind]; P[s] = P0[s] + O[s] * b[..., None]
        F, _ = look(P, G); hit = [bool((F[v - 10:v + 11, u - 10:u + 11] & Q.bits(kind)).any()) for v, u in q]; m = np.ones((h, w), bool); [m.__setitem__((slice(max(v - 42, 0), v + 43), slice(u - 42, u + 43)), False) for v, u in q]; f = int(((F != 0) & m).sum()); print(f"{kind}: {len(q)} put in, {np.mean(hit):.3f} found, {f} nodes marked elsewhere", flush=True); ok &= np.mean(hit) >= .95 and not f
    P = P0.copy(); q = [(v, w - u) for v in (68, 188) for u in (75, 200)]; r = np.hypot(P0[..., 1] - 700 - .04 * P0[..., 0], P0[..., 2] - 720 + .03 * P0[..., 0])   # four bits of the last turn, 116 x 116 nodes, laid on the case
    for v, u in q: s = (slice(v - 58, v + 58), slice(u - 58, u + 58)); f = ((SHELL + 7) / r[s])[..., None]; c = np.stack([700 + .04 * P0[s][..., 0], 720 - .03 * P0[s][..., 0]], -1); P[s][..., 1:] = c + (P0[s][..., 1:] - c) * f
    F, _ = look(P, G); m = np.zeros((h, w), bool); [m.__setitem__((slice(v - 60, v + 60), slice(u - 60, u + 60)), True) for v, u in q]; c = (F & Q.bits("CASE")) != 0; hit = [float(c[v - 56:v + 56, u - 56:u + 56].mean()) for v, u in q]; print("CASE: 4 put in, shares marked to within 2 nodes of their edge", np.round(hit, 3), ", nodes marked elsewhere", int((c & ~m).sum()), flush=True); ok &= min(hit) > .95 and not (c & ~m).any()
    return ok
if __name__ == "__main__":
    ok = True
    for nm, a in (("plain", dict(fold=False)), ("folds", {}), ("noise", dict(noise=.35))):
        P, C = spiral(**a); G = np.full(P.shape[:2], 3, "u1"); F, T, L, out = run(P, G, C, nm); c = count(F); th = np.arctan2(P[..., 1] - 700 - .04 * P[..., 0], P[..., 2] - 720 + .03 * P[..., 0]); back = float((np.diff(np.unwrap(th, axis=1), axis=1) < 0).mean()); print(f"{nm}: {G.size} nodes, {back:.4f} of the way goes back (real folds), turns {T.min():.2f} to {T.max():.2f}; faults {c or 'none'}, left out {len(L)}", flush=True); c.pop("PRESSED", 0); inner = T < T.min() + 1; core = F & K["CORE"] > 0; own = not (core & (T > T.min() + 1.02)).any() and core[:-1][inner[:-1]].mean() > .98; c.pop("CORE", 0); print(f"   not judged for order: the innermost turn and nothing else: {own}", flush=True); ok &= not c and not len(L) and own
        if c or len(L) or "-v" in sys.argv: print(out)
    P0, C = spiral(noise=.2); h, w = P0.shape[:2]; N = normals(P0); S = np.linalg.norm(P0[0, :, 1:] - np.array([704., 717.]), axis=1); out = np.sign(np.median(np.einsum("ijk,ijk->ij", N[:, :, 1:], P0[:, :, 1:] - np.stack([700 + .04 * P0[..., 0], 720 - .03 * P0[..., 0]], -1)))); O = N * out   # O: away from the core
    rng = np.random.default_rng(5); step = lambda u: int(np.argmin(np.where(np.abs(np.arange(w) - u) > 60, np.linalg.norm(P0[128, :] - (P0[128, u] + O[128, u] * PITCH), axis=1), 1e9)))   # the column of the next turn out, there
    d2 = np.linalg.norm(np.diff(P0[128], 2, axis=0), axis=1); calm = np.convolve(d2 < 1.6, np.ones(61), "same") > 60.5   # away from the folds
    def places(n, m=26, lo=.12, hi=.86, two=False):
        r = []; taken = []
        for _ in range(100000):
            v, u = int(rng.integers(m, h - m)), int(rng.integers(int(lo * w), int(hi * w)))
            if not calm[u]: continue
            new = [(v, u)] + ([(v, step(u))] if two else [])
            if all(calm[y] and all(abs(x - a) > 2 * m or abs(y - b) > 2 * m for a, b in taken) for x, y in new): r.append((v, u)); taken += new
            if len(r) == n: break
        return r
    hat = lambda k, a, b: np.clip((b - np.abs(k)) / (b - a), 0, 1); vv, uu = np.mgrid[-24:25, -24:25]
    def plant(kind, P, G, v, u):   # puts one fault in; the nodes (rows, columns) where it must be seen
        s = (slice(v - 24, v + 25), slice(u - 24, u + 25)); bump = lambda q: P.__setitem__(s, P0[s] + O[s] * q[..., None]); H2 = hat(vv, 9, 20) * hat(uu, 9, 20); e = lambda a, b=None: (slice(v - a, v + a + 1), slice(u - (b or a), u + (b or a) + 1))
        if kind == "OUT": P[v, u] = (0, 0, 0) if rng.random() < .5 else P0[v, u] * (-1, 1, 1); return e(1)
        if kind == "LONG": P[v - 3:v + 4, u - 3:u + 4] += (17 if rng.random() < .5 else -17) * np.array([1., 0, 0]); return e(5)
        if kind == "SHORT": P[v, u + 1] = P0[v, u] + .1 * (P0[v, u + 1] - P0[v, u]); return e(2)
        if kind == "NEEDLE": P[v, u] = P0[v, u] + .5 * (P0[v, u + 1] - P0[v, u]) + .46 * (P0[v + 1, u] - P0[v, u]); return e(2)
        if kind == "DOUBLE":   # laid back over itself for six nodes, .3 sheets off
            k = np.arange(1, 7); P[v - 8:v + 9, u + 1:u + 7] = P0[v - 8:v + 9, u - 1:u - 7:-1] + 2. * O[v - 8:v + 9, u - 1:u - 7:-1]; return e(8, 7)
        if kind == "CREASE": q = np.maximum(0, 22 - 15. * np.abs(uu[24, 24 - 2:24 + 3])); P[v - 8:v + 9, u - 2:u + 3] += O[v - 8:v + 9, u - 2:u + 3] * q[None, :, None]; return e(8, 3)
        if kind == "RADIUS":   # turned round its back in two steps of 85 degrees, neither a crease by itself
            t = P0[v, u + 1] - P0[v, u - 1]; t /= np.linalg.norm(t); g = np.deg2rad([0, 0, 0, 85, 170, 175, 178, 180]); q = np.cumsum(np.stack([8 * np.cos(g), 8 * np.sin(g)], 1), 0) - (24, 0)
            for m in range(-6, 7): P[v + m, u - 2:u + 6] = P0[v + m, u] + q[:, :1] * t + q[:, 1:] * O[v, u]
            return e(5, 3)
        if kind == "ZIGZAG": n = int(rng.integers(6, 10)); k = np.arange(n); a = 2.6 * (-1.) ** k; (P[v, u:u + n].__iadd__(O[v, u:u + n] * a[:, None]) if rng.random() < .5 else P[v:v + n, u].__iadd__(O[v:v + n, u] * a[:, None])); return (slice(v - 1, v + n + 1), slice(u - 1, u + n + 1))
        if kind == "CUT": bump(1.5 * PITCH * H2); return e(20)
        if kind == "CLOSE": bump((PITCH - 3) * H2); return e(8)
        if kind == "PRESSED": bump((PITCH - 9) * H2); return e(8)
        if kind == "ORDER":   # two turns change places
            j = step(u); a, b = (slice(v - 12, v + 13), slice(u - 12, u + 13)), (slice(v - 12, v + 13), slice(j - 12, j + 13)); P[a] += O[a] * PITCH; P[b] -= O[b] * PITCH; return e(9), (slice(v - 9, v + 10), slice(j - 9, j + 10))   # (which of the two is called wrong is open)
        if kind == "SIDE":   # an island laid the wrong way round
            P[v - 14:v + 15, u - 14:u + 15] = P0[v - 14:v + 15, u - 14:u + 15][:, ::-1]; G[v - 16:v + 17, u - 16:u + 17] = 0; G[v - 14:v + 15, u - 14:u + 15] = 3; return e(12)
        if kind == "LEFT": G[v - 14:v + 15, u - 14:u + 15] = 0; return e(12)
    for kind in ("OUT", "LONG", "SHORT", "NEEDLE", "DOUBLE", "CREASE", "RADIUS", "ZIGZAG", "CUT", "CLOSE", "PRESSED", "ORDER", "SIDE", "LEFT"):
        P, G = P0.copy(), np.full((h, w), 3, "u1"); q = places(60, two=kind == "ORDER"); s = [plant(kind, P, G, v, u) for v, u in q]; F, T, L, o = run(P, G, C, "bad"); b = K[kind]
        if kind == "LEFT": ij = L[:, 5:7].copy().view("u4"); hit = [bool(((np.abs(L[:, 0] - P0[v, u, 0]) < 90) & (np.linalg.norm(P0[(ij[:, 0] // w).astype(int), (ij[:, 0] % w).astype(int)] - P0[v, u], axis=1) < 130)).any()) for v, u in q]
        else: hit = [any(bool((F[x] & b).any()) for x in (a if isinstance(a[0], tuple) else (a,))) for a in s]
        if '-v' in sys.argv and min(hit) == 0: print('   missed:', [(v, u, round(float(T[v, u]), 2)) for (v, u), k in zip(q, hit) if not k])
        good = np.mean(hit); ok &= good >= .95; print(f"{kind}: {len(q)} put in, {good:.3f} found; all bits then: {count(F)}, left out {len(L)}", flush=True)
    ok &= ragged(); ok &= torn(); ok &= mirrored(); ok &= flattest()
    if os.environ.get("SCANLIB"): ok &= scantest()
    print("GEOTEST", "passed" if ok else "FAILED"); sys.exit(not ok)
