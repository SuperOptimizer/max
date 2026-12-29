"""linkscan.py J RAW OUTDIR SLAB..: each of v3's links weighed by the scan, for units.py LINKW=OUTDIR (OUTDIR/K.npy, one factor a link, in J.graph's order).
A link to the next sheet: half way between the two patches, straight across from the plane of one to the plane of the other: how much papyrus (grey over 45 times um) lies between, in sheets? About one: the link counts NEXTW times; under a half or 1.5 and more: a tenth. A link along one sheet: the two planes at that place should be one; .3 of a sheet's distance and more apart: a tenth, under .06: CLEAN times; TILT=20: and patches that lean against each other by more than TILT degrees fall from there to a tenth at TILT + 15 (they are 300 um apart; no sheet outside the core turns so fast, and where two sheets run into one, patches do); and with AIR=1 on the way from middle to middle there should be papyrus: any air: a tenth. Marked down: written under 0. ODDS=1: a link weighs by how sure its kind is, not by how large its face is: 500 along a sheet, 300 to the next with one sheet between, 100 not looked at, 10 marked down, all times w / (w + 10); for units.py with AGREEW and ALONGW small. RAW: level-1 chunks (rawup.py). ONE: grey um of one sheet (massjudge.py gives it); 0: taken here, the median between the ends of links to the next sheet, 70 to 130 um apart, all of it papyrus (over 80), in three slabs, the middle one of the three figures"""
import sys, os, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV, sys.argv = sys.argv, sys.argv[:1]; import joinslabs as J
from concurrent.futures import ThreadPoolExecutor
D, RAW, OUT = AV[1:4]; UM = float(os.environ.get("UM", 9.362)); ONE = float(os.environ.get("ONE", 7334)); NW = float(os.environ.get("NEXTW", 8)); LOW = float(os.environ.get("LOW", .1)); ODDS = bool(int(os.environ.get("ODDS", 0))); AIR = bool(int(os.environ.get("AIR", 0))); CLEAN = float(os.environ.get("CLEAN", 1)); TILT = float(os.environ.get("TILT", 0)); os.makedirs(OUT, exist_ok=True); ch = {}
def chunk(k):
    if k not in ch: f = f"{RAW}/{k[0]}_{k[1]}_{k[2]}"; ch[k] = np.fromfile(f, "u1").reshape(128, 128, 128) if os.path.exists(f) and os.path.getsize(f) else None
    return ch[k]
def scan(P):
    q = np.rint(P).astype("i4"); b = q >> 7; key = (b[:, 0].astype("i8") << 40) + (b[:, 1].astype("i8") << 20) + b[:, 2]; o = np.zeros(len(q), "u1"); s = np.argsort(key, kind="stable"); ks = key[s]; i = np.r_[0, np.nonzero(np.diff(ks))[0] + 1, len(ks)] if len(ks) else np.zeros(1, "i8")
    for u, v in zip(i[:-1], i[1:]):
        e = s[u:v]; c = chunk(tuple(int(t) for t in b[e[0]]))
        if c is not None: r = q[e] & 127; o[e] = c[r[:, 0], r[:, 1], r[:, 2]]
    return o
def calibrate(k):
    g = np.load(f"{D}/{k}.geo.npz"); C = g["c"].astype("f8"); V = g["v"].astype("f8"); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6); fa = g["faces"]; _, _, E, S = J.graph(D, int(k)); a, b = E["a"], E["b"]; ok = (a < len(C)) & (b < len(C)) & (abs(J.net(E, S)) == 1); ok[ok] = (fa[a[ok]] > 60) & (fa[b[ok]] > 60); q = np.nonzero(ok)[0]; q = np.sort(q[np.random.default_rng(3).permutation(len(q))[:400000]]); d = C[b[q]] - C[a[q]]; h = abs((d * V[a[q]]).sum(1)); lat = np.sqrt(np.maximum((d ** 2).sum(1) - h ** 2, 0)); L = h * 2 * UM; g = (lat < 7) & (L > 70) & (L < 130); q, L = q[g], L[g]
    v = way(C[a[q]], C[b[q]], 41); m = (np.clip(v - 45, 0, None).mean(1) * L)[v.min(1) > 80]; print(f"one sheet: {np.median(m):.0f} grey um ({len(m)} links of slab {k}; 25 and 75 %: {np.percentile(m, 25):.0f} {np.percentile(m, 75):.0f})", flush=True); assert len(m) > 1000; return float(np.median(m))
def way(a, b, n): t = np.linspace(0, 1, n)[None, :, None]; return scan((a[:, None] * (1 - t) + b[:, None] * t).reshape(-1, 3)).reshape(-1, n).astype("f4")
if ONE == 0: K = AV[4:]; ONE = float(np.median([calibrate(K[len(K) * i // 4]) for i in (1, 2, 3)]))
for k in AV[4:]:
    g = np.load(f"{D}/{k}.geo.npz"); C = g["c"].astype("f8"); V = g["v"].astype("f8"); fa = g["faces"].astype("f8"); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6); s = np.load(f"{D}/{k}.spc.npy")[:len(C)] / 8.; _, _, E, S = J.graph(D, int(k)); net = J.net(E, S); a, b = E["a"], E["b"]; f = np.ones(len(E), "f4"); m = np.full(len(E), np.nan, "f4"); ok = (a < len(C)) & (b < len(C)); ok[ok] = (fa[a[ok]] > 20) & (fa[b[ok]] > 20) & (s[a[ok]] > 0) & (s[b[ok]] > 0); q = np.nonzero(ok)[0]; q = q[np.lexsort((C[a[q], 2] // 128, C[a[q], 1] // 128, C[a[q], 0] // 128))]
    def one(q):
        A, B = a[q], b[q]; M = (C[A] + C[B]) / 2; na, nb = V[A], V[B] * np.sign((V[A] * V[B]).sum(1))[:, None]; n = na + nb; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        ta = ((C[A] - M) * na).sum(1) / np.maximum((n * na).sum(1), .3); tb = ((C[B] - M) * nb).sum(1) / np.maximum((n * nb).sum(1), .3); pa, pb = M + n * ta[:, None], M + n * tb[:, None]; h = abs(tb - ta); nx = abs(net[q]) == 1; al = net[q] == 0; r = np.ones(len(q), "f4"); y = np.full(len(q), np.nan, "f4")
        v = way(pa[nx], pb[nx], 41); w = np.clip(v - 45, 0, None).mean(1) * h[nx] * 2 * UM / ONE; y[nx] = w; r[nx] = np.interp(w, [.4, .6, .8, 1.3, 1.5, 1.6], [LOW, NW / 2, NW, NW, NW / 2, LOW])
        c = way(C[A[al]], C[B[al]], 21); d = h[al] / ((s[A[al]] + s[B[al]]) / 2); y[al] = d; r[al] = np.where((d > .3) | (AIR & (c.min(1) < 45)), LOW, np.interp(d, [.06, .15], [CLEAN, 1])); r[al] = np.where(TILT > 0, np.minimum(r[al], np.interp(np.degrees(np.arccos(np.clip((na[al] * nb[al]).sum(1), 0, 1))), [TILT, TILT + 15], [CLEAN, LOW])), r[al]); return q, r, y, (c.min(1) < 45).sum()
    air = 0
    with ThreadPoolExecutor(40) as p:
        for i, r, y, z in p.map(one, [q[i:i + 20000] for i in range(0, len(q), 20000)]): f[i] = r; m[i] = y; air += z
    W = E["w"].astype("f8"); g = np.where(f < 1, -f, f)
    if ODDS: nx = abs(net) == 1; g = np.where(f < 1, -.1, np.where(nx, 1 + 2 * np.clip((f - 1) / (NW - 1), 0, 1), 5.)) * 100 / (W + 10); g[~np.isfinite(g)] = 1
    np.save(f"{OUT}/{k}.npy", g.astype("f4")); nx = (abs(net) == 1) & ok; al = (net == 0) & ok; sh = lambda t, c: (W * c)[t].sum() / W[t].sum()
    print(f"slab {k}: links {len(E)}, looked at {ok.mean():.3f}; to the next: papyrus between .8 to 1.3 {sh(nx, (m > .8) & (m < 1.3)):.3f}, under a half {sh(nx, m < .5):.3f}, 1.5 and more {sh(nx, m > 1.5):.3f} of the weight; along: off the plane {sh(al, m > .3):.3f}, air between {air / max(al.sum(), 1):.3f} of the links, in all marked down {sh(al, f < 1):.3f}", flush=True)
