"""redwhy.py OUT LAY.npz J UW.n RAWURL OUTDIR [N 30000] [LOOK 20]: why two claims over .15 mm apart want one pixel of a laid strip (docs/wsm.md, "Working round v3's quirks"). For N red pixels drawn at random: the claims as redkind.py finds them; the turns between the two by v3's own links, summed along the strongest path of links inside .56 mm round them (links the count misses too); whether both claims' patches are held by met links of one sheet inside that ball; the red's width there. OUTDIR/why.npy, why.txt.
LOOK places of them (the first drawn) as sections of the scan (level 0, plain zarr RAWURL, chunks of 128): 512 x 512 voxels at the height of the first claim, patches within .15 mm of the plane as strokes by their number less the first claim's (green 0, red +1, blue -1, grey others), the claims ringed white and yellow; OUTDIR/look-*.png, look.txt"""
import sys, os, heapq, time, urllib.request, urllib.error, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt as edt
from multiprocessing import Pool
O, L, D, UN, U, OD = AV[1:7]; N = int(AV[7]) if len(AV) > 7 else 30000; LOOK = int(AV[8]) if len(AV) > 8 else 20; NP = int(os.environ.get("NP", 8)); os.makedirs(OD, exist_ok=True); h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; mm = Q * 18.724e-3
t = np.fromfile(O + ".two.u8", "u1").reshape(h, w) > 0; rng = np.random.default_rng(20); k = np.nonzero(t)[0]; k = np.flatnonzero(t) if t.ndim == 2 else k; area = len(k) * mm * mm / 100; k = rng.permutation(k)[:N]; r, c = np.divmod(k, w); W = np.zeros(len(k), "f4"); d = edt(t)
for R in (2, 4, 7, 14, 27): e = edt(d <= R); W[e[r, c] <= R] = 0; m = np.zeros(len(k), bool); m = edt(~(d > R))[r, c] <= R; W[m] = 2 * R * mm   # the widest disc of red that holds the pixel
del d
Z = np.load(L); ks = [int(q) for q in Z["slabs"]]; F = {a: Z[a] for a in ("U", "T", "x", "n", "E", "node", "leaf")}; F["n"] = F["n"] / np.maximum(np.linalg.norm(F["n"], axis=1, keepdims=True), 1e-6); p = np.stack([(c + .5) * Q + u0, (r + .5) * Q + v0], 1); I = cKDTree(F["U"]).query_ball_point(p, 12., workers=NP); J.say(f"{area:.0f} cm2 red, {len(k)} pixels")
P = np.full((len(k), 2), -1); G = np.full((len(k), 3), np.nan, "f4")
for i, q in enumerate(I):
    if len(q) < 2: continue
    q = np.array(q); d = p[i] - F["U"][q]; Y = F["x"][q] + F["E"][q, 0] * d[:, :1] + F["E"][q, 1] * d[:, 1:]; a = np.argmin((d * d).sum(1)); g = np.linalg.norm(Y - Y[a], axis=1); b = np.argmax(g)
    if g[b] >= 6: v = Y[b] - Y[a]; n = F["n"][q[a]]; P[i] = q[a], q[b]; G[i] = abs(v @ n), abs(n @ F["n"][q[b]]), F["T"][q[b]] - F["T"][q[a]]
E, S, at, ne = J.joined(D, ks); n = at[-1]; cn = np.fromfile(UN, "i4"); assert len(cn) == n; a, b = E["a"], E["b"]; net = J.net(E, S); met = cn[b] - cn[a] == E["k"]; J.say(f"{len(E)} links, missed {E['w'][~met].sum() / E['w'].sum():.4f}")
nd = F["node"]; lay = np.full(n, -1, "i4"); lay[nd] = np.arange(len(nd)); keep = (lay[a] >= 0) & (lay[b] >= 0); a, b, net, wt, met = lay[a[keep]], lay[b[keep]], net[keep].astype("i1"), E["w"][keep].astype("f4"), met[keep]; del E
src = np.r_[a, b]; o = np.argsort(src, kind="stable"); ptr = np.searchsorted(src[o], np.arange(len(nd) + 1)); dst, kk, ww, mt = np.r_[b, a][o], np.r_[net, -net][o], np.r_[wt, wt][o], np.r_[met, met][o]; del src, o, a, b, net, wt, met; X = F["x"]
def path(i):   # the turns between the two claims by the strongest path; the path's weakest link and whether one of its links is missed; whether met links alone of one sheet join them
    a, b = P[i]
    if a < 0: return np.nan, np.nan, np.nan, np.nan
    mid = (X[a] + X[b]) / 2; R2 = max(30., np.linalg.norm(X[a] - X[b]) / 2 + 12) ** 2; best = {a: 0.}; res = {}; H = [(0., a, 0, 1e9, 0)]
    while H:
        d, q, s, lo, ms = heapq.heappop(H)
        if q in res: continue
        res[q] = s, lo, ms
        if q == b: break
        for j in range(ptr[q], ptr[q + 1]):
            y = int(dst[j]); e = d + 1 / ww[j]
            if y not in res and e < best.get(y, 1e9) and ((X[y] - mid) ** 2).sum() < R2: best[y] = e; heapq.heappush(H, (e, y, s + int(kk[j]), min(lo, ww[j]), ms + (not mt[j])))
    one = {a}; st = [a]
    while st:
        q = st.pop()
        for j in range(ptr[q], ptr[q + 1]):
            y = int(dst[j])
            if mt[j] and kk[j] == 0 and y not in one and ((X[y] - mid) ** 2).sum() < R2: one.add(y); st.append(y)
    return (*res[b], b in one) if b in res else (np.nan, np.nan, np.nan, b in one)
with Pool(NP) as q: V = np.array(q.map(path, range(len(k)), 200), "f8")
np.save(f"{OD}/why.npy", np.column_stack([r, c, W, G, V, F["x"][P[:, 0], 0] * 2, F["T"][P[:, 0]]])); ok = P[:, 0] >= 0; s = np.where(np.isnan(V[:, 0]), 9, np.clip(abs(V[:, 0]), 0, 3)); out = open(f"{OD}/why.txt", "w")
def say(x): print(x, flush=True); out.write(x + "\n")
say(f"{area:.0f} cm2 red; {ok.sum()} of {len(k)} pixels with two claims found again; shares of these")
for nm, m in (("all", ok), *((f"red {lo:.1f} to {hi:.1f} mm wide", ok & (W >= lo - .01) & (W < hi - .01)) for lo, hi in ((0, .3), (.3, 1.05), (1.05, 2.1), (2.1, 99)))):
    if m.sum(): say(f"  {nm}: {m.sum() / ok.sum():.3f}; turns between the claims by v3's links: 0 {np.mean(s[m] == 0):.3f}, 1 {np.mean(s[m] == 1):.3f}, 2 {np.mean(s[m] == 2):.3f}, more {np.mean(s[m] == 3):.3f}, no path {np.mean(s[m] == 9):.3f}; joined by met links of one sheet {np.nanmean(V[m, 3]):.3f}; the path has a missed link {np.nanmean(V[m, 2] > 0):.3f}; mm apart along the normal {np.median(G[m, 0]) * 18.724e-3:.3f}")
for j in range(4): m = ok & (s == j); m.sum() and say(f"  {j} turns between: mm along the normal 10 50 90 % {np.percentile(G[m, 0], [10, 50, 90]) * 18.724e-3}, over 45 degrees {np.mean(G[m, 1] < .7):.3f}, counts apart by {np.median(abs(G[m, 2])):.2f}")
from PIL import Image, ImageDraw
def chunk(q):
    f = f"{OD}/raw-{q[0]}_{q[1]}_{q[2]}"
    if not os.path.exists(f):
        for _ in range(6):
            try: b_ = urllib.request.urlopen(f"{U}/0/{q[0]}/{q[1]}/{q[2]}", timeout=60).read(); break
            except urllib.error.HTTPError as e_:
                if e_.code in (403, 404): b_ = bytes(128 ** 3); break
            except OSError: time.sleep(1)
        open(f, "wb").write(b_)
    return np.fromfile(f, "u1").reshape(128, 128, 128)
xt = cKDTree(X); lk = open(f"{OD}/look.txt", "w"); n_ = 0
for i in np.nonzero(ok)[0]:
    if n_ >= LOOK: break
    a, b = P[i]; z = int(round(float(X[a, 0]) * 2 - .5))
    y0, x0 = (int(v) * 2 - 256 for v in np.rint((X[a, 1:] + X[b, 1:]) / 2)); im = np.zeros((512, 512), "u1")
    for cy in range(y0 // 128, (y0 + 511) // 128 + 1):
        for cx in range(x0 // 128, (x0 + 511) // 128 + 1): q = chunk((z // 128, cy, cx))[z % 128]; ya, xa = max(cy * 128, y0), max(cx * 128, x0); ye, xe = min(cy * 128 + 128, y0 + 512), min(cx * 128 + 128, x0 + 512); im[ya - y0:ye - y0, xa - x0:xe - x0] = q[ya - cy * 128:ye - cy * 128, xa - cx * 128:xe - cx * 128]
    v = Image.fromarray(np.clip((im.astype("f4") - 50) * 1.6, 0, 255).astype("u1")).resize((1024, 1024), Image.BICUBIC).convert("RGB"); B = Image.new("RGB", (2052, 1024)); B.paste(v, (0, 0)); g = ImageDraw.Draw(v); q = np.array(xt.query_ball_point(np.r_[z / 2 + .25, (y0 + 256) / 2, (x0 + 256) / 2], 185.)); q = q[abs(X[q, 0] * 2 - .5 - z) < 14]
    for y in q:
        m = F["n"][y]; dr = np.array([-m[2], m[1]]); l_ = np.linalg.norm(dr)
        if l_ < .2: continue
        dr = dr / l_ * 11; py, px = (X[y, 1] * 2 - y0) * 2, (X[y, 2] * 2 - x0) * 2; dT = F["T"][y] - F["T"][a]; j = int(np.rint(dT)); g.line([px - dr[1], py - dr[0], px + dr[1], py + dr[0]], fill={0: (60, 255, 60), 1: (255, 70, 60), -1: (80, 140, 255)}.get(j, (150, 150, 150)), width=3 if F["leaf"][y] == 0 else 1)
    for y, col in ((a, (255, 255, 255)), (b, (255, 255, 0))): py, px = (X[y, 1] * 2 - y0) * 2, (X[y, 2] * 2 - x0) * 2; g.ellipse([px - 17, py - 17, px + 17, py + 17], outline=col, width=3)
    B.paste(v, (1028, 0)); B.save(f"{OD}/look-{n_:02d}.jpg", quality=85); lk.write(f"{n_} row {r[i]} column {c[i]} z y x {X[a] * 2} and {X[b] * 2}; width {W[i]:.2f} mm, normal {G[i, 0] * 18.7e-3:.2f} mm, angle {G[i, 1]:.2f}, counts apart {G[i, 2]:.2f}; links say {V[i, 0]} turns, weakest {V[i, 1]}, missed on it {V[i, 2]}, one sheet {V[i, 3]}\n"); n_ += 1
lk.close(); J.say("REDWHY DONE")
