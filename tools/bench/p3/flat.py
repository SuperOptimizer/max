"""flat.py make MAP UMB OUT V U H W [RAMP F0 F1]: a second reading of hard ground, flattened (docs/wsm.md, "A second reading, flattened"). MAP: an unwrapped map (mappack.py unpack); V U H W: rows and columns of its pixels. The CT (raw, 9.4 um, over https) sampled on our own surface there and between it and the turns out and in, HALF (6) of them either way, each STRETCH (16) voxels apart: OUT.u8 (depth x up x along, a voxel 9.36 um in the plane), OUT.npz (the places of the turns on the grid, the turn).
RAMP: the surface is laid wrong on purpose: from the fraction F0 to F1 of the width it climbs by RAMP turns and stays there.
flat.py read OUT TILES: what the net's tiles (wsm tiles over OUT.u8) say the count of the laid surface does along it: a map of the net's count less ours, tiles put together by whole turns: OUT-e.npy, and prints how it steps"""
import sys, os, glob, numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, gaussian_filter, zoom
AV = sys.argv; HALF = int(os.environ.get("HALF", 6)); STR = float(os.environ.get("STRETCH", 16)); ST = 8; U_ = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr"; CH = os.environ.get("CHUNKS", "data/p3flat/raw")
class Strip:
    def __init__(s, M, UMB):
        s.h, s.w, s.u0, s.v0, s.Q = [f(v) for f, v in zip((int, int, float, float, float), open(M + ".txt").read().split())]; s.X = np.memmap(M + ".xyz.f4", "f4", "r", shape=(s.h, s.w, 3)); s.G = np.memmap(M + ".g.u8", "u1", "r", shape=(s.h, s.w)); s.UB = np.loadtxt(UMB); P = np.array(s.X[ST // 2::ST, ST // 2::ST]); g = np.isfinite(P[..., 0]); s.P = P
        a = np.full(g.shape, np.nan); a[g] = s.angle(P[g]); c = np.exp(2j * np.pi * np.where(g, a, 0)) * g; m = np.angle(gaussian_filter(c.sum(0).real, 2) + 1j * gaussian_filter(c.sum(0).imag, 2)) / (2 * np.pi); m = np.unwrap(m, period=1.); m *= 1; s.sg = 1 if m[-1] > m[0] else -1; m *= s.sg; r = s.sg * a - m; s.T = m + r - np.rint(r); s.T -= np.floor(np.nanmin(s.T)); s.g = g; s.py, s.px = np.nonzero(g); s.TR = cKDTree(np.c_[P[g], s.T[g] * 200.])
    def angle(s, p): z = p[..., 0] * 2; return np.arctan2(p[..., 1] * 2 - np.interp(z, s.UB[:, 0], s.UB[:, 1]), p[..., 2] * 2 - np.interp(z, s.UB[:, 0], s.UB[:, 2])) / (2 * np.pi)
    def turn(s, p, t):   # places p, their turns t -> the nearest place of the turn t on the strip's coarse grid, moved into p's normal by the sheet's plane there
        d, i = s.TR.query(np.c_[p, t * 200.], workers=8, distance_upper_bound=90); return d, np.where(np.isfinite(d), i, 0)
def ct(lo, hi, A):   # voxels lo .. hi of level 2, only the chunks near the places A (cells)
    import urllib.request as R, urllib.error; from concurrent.futures import ThreadPoolExecutor
    os.makedirs(CH, exist_ok=True); lo, hi = np.maximum(lo, 0), hi; V = np.zeros(hi - lo, "u1"); K = np.unique(np.concatenate([np.unique((np.maximum(A.reshape(-1, 3) * 2 + d, 0).astype("i8") >> 7) @ np.array([1 << 20, 1 << 10, 1])) for d in np.array(np.meshgrid(*[(-14, 14)] * 3)).T.reshape(-1, 3)])); K = [(k >> 20, k >> 10 & 1023, k & 1023) for k in K.tolist()]
    def one(k):
        f = f"{CH}/{k[0]}_{k[1]}_{k[2]}"
        if not os.path.exists(f):
            for _ in range(8):
                try: b = R.urlopen(f"{U_}/2/{k[0]}/{k[1]}/{k[2]}", timeout=60).read(); break
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404): b = b""; break
                except OSError: pass
            else: raise SystemExit("chunk")
            open(f + ".part", "wb").write(b); os.replace(f + ".part", f)
        b = np.fromfile(f, "u1")
        if len(b) != 128 ** 3: return
        b = b.reshape(128, 128, 128); o = np.array(k) * 128; a, z = np.maximum(o, lo), np.minimum(o + 128, hi)
        if (z > a).all(): V[tuple(slice(p - q, r - q) for p, q, r in zip(a, lo, z))] = b[tuple(slice(p - q, r - q) for p, q, r in zip(a, o, z))]
    with ThreadPoolExecutor(16) as e: list(e.map(one, K))
    return V
def make(S, OUT, v0, u0, H, W, ramps=((0., 0., 0.),)):   # one block, for each ramp (turns, from, to) a stretch of OUT.u8 behind the last
    vs, us = np.arange(v0, v0 + H, 2.), np.arange(u0, u0 + W, 2.); vv, uu = np.meshgrid(vs, us, indexing="ij"); P0 = np.array(S.X[v0:v0 + H:2, u0:u0 + W:2]); bad = ~np.isfinite(P0[..., 0])
    if bad.any(): from scipy.ndimage import distance_transform_edt as edt; i = edt(bad, return_distances=False, return_indices=True); P0 = P0[tuple(i)]
    k = (int(v0 + H / 2) // ST, int(u0 + W / 2) // ST); T0 = map_coordinates(np.nan_to_num(S.T, nan=np.nanmedian(S.T[k[0], k[1] - 9:k[1] + 9])), [(vv - ST / 2) / ST, (uu - ST / 2) / ST], order=1, mode="nearest"); sm = lambda A, q: np.stack([gaussian_filter(A[..., c], q, mode="nearest") for c in range(3)], -1); N = np.cross(np.gradient(sm(P0, 4), axis=1), np.gradient(sm(P0, 4), axis=0)); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    out, miss, IX = [], [], []; HL = HALF + int(np.ceil(max(abs(r[0]) for r in ramps)))
    for sd in (1, -1):   # turn by turn outwards and inwards: the place on the next turn along the last one's normal
        P, n = P0.copy(), N.copy(); L = []; I = []
        for j in range(1, HL + 1):
            g = P + sd * 7. * n; d, i = S.turn(g.reshape(-1, 3), (T0 + sd * j).ravel()); q = S.P[S.g][i]; nq = GN[i] if (GN := getattr(S, "GN", None)) is not None else None
            if nq is None:
                E = S.P; a = np.full(E.shape, np.nan); a[1:-1, 1:-1] = np.cross(E[1:-1, 2:] - E[1:-1, :-2], E[2:, 1:-1] - E[:-2, 1:-1]); a /= np.maximum(np.linalg.norm(a, axis=2, keepdims=True), 1e-9); S.GN = np.nan_to_num(a[S.g]); nq = S.GN[i]
            e = ((q - P.reshape(-1, 3)) * nq).sum(1) / np.where(abs((nq * n.reshape(-1, 3)).sum(1)) < .3, np.nan, (nq * n.reshape(-1, 3)).sum(1)); e = sd * e; ok = np.isfinite(d) & (d < 40) & np.isfinite(e) & (e > 1.5) & (e < 20); e = np.where(ok, e, np.nan).reshape(vv.shape); m = np.isfinite(e); w = gaussian_filter(m.astype("f8"), 6, mode="nearest"); fill = gaussian_filter(np.where(m, e, 0), 6, mode="nearest") / np.maximum(w, 1e-6); fill = np.where(w > .02, fill, 7.); e = np.where(m, np.clip(e, fill - 2.5, fill + 2.5), fill); e = gaussian_filter(e, 1.5, mode="nearest"); P = P + sd * e[..., None] * n; P = sm(P, 1.); L.append(P); miss.append(1 - m.mean()); I.append(np.where(ok.reshape(vv.shape), i.reshape(vv.shape), -1).astype('i4')); n = np.cross(np.gradient(sm(P, 4), axis=1), np.gradient(sm(P, 4), axis=0)); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
        out.append(L); IX.append(I)
    A = np.stack(out[1][::-1] + [P0] + out[0])   # turns -HL .. HL x h x w x 3
    D = int(round(2 * HALF * STR)); t = (np.arange(D) - D / 2 + .5) / STR; hh, ww = int(H * 8), int(W * 8); V = np.zeros((D, hh, ww * len(ramps)), "u1"); vi, ui = (np.arange(hh) + .5) / 16 - .5, (np.arange(ww) + .5) / 16 - .5; lo = np.floor(A.reshape(-1, 3).min(0) * 2).astype(int) - 4; hi = np.ceil(A.reshape(-1, 3).max(0) * 2).astype(int) + 6; print("CT", (hi - lo).tolist(), f"{np.prod(hi - lo) / 1e9:.1f} GB; sheets not found at {np.round(miss, 3).tolist()}", flush=True); C = ct(lo, hi, A)
    from concurrent.futures import ThreadPoolExecutor
    def lay(jq):
        j, q0 = jq; ramp, f0, f1 = ramps[q0]; f = np.clip((np.arange(len(us)) / len(us) - f0) / max(f1 - f0, 1e-9), 0, 1); r = ramp * f * f * (3 - 2 * f); ii = np.clip(ui, 0, len(us) - 1); jj = np.clip(vi, 0, len(vs) - 1); tau = t[j] + np.interp(ii, np.arange(len(us)), r) + HL; k = np.clip(np.floor(tau).astype(int), 0, 2 * HL - 1); fr = tau - k; uc = np.arange(ww); a = np.zeros((hh, ww, 3), "f4")
        for kk in np.unique(k):
            m = k == kk
            for q, wt in ((kk, 1 - fr[m]), (kk + 1, fr[m])): a[:, m] += np.stack([map_coordinates(A[q][..., c], np.meshgrid(jj, ii[m], indexing="ij"), order=1) for c in range(3)], -1) * wt[None, :, None]
        V[j, :, q0 * ww:q0 * ww + ww] = map_coordinates(C, np.moveaxis(a * 2 + .5 - lo, -1, 0), order=1, mode="constant")
    with ThreadPoolExecutor(4) as e: list(e.map(lay, [(j, q) for q in range(len(ramps)) for j in range(D)]))
    V.tofile(OUT + ".u8"); d, i = S.TR.query(np.c_[P0.reshape(-1, 3), T0.ravel() * 200.], workers=8); I = np.stack(IX[1][::-1] + [np.where(d < 12, i, -1).reshape(vv.shape).astype('i4')] + IX[0]); np.savez_compressed(OUT + ".npz", I=I, A=A.astype("f4"), T0=T0.astype("f4"), g=np.array(S.G[v0:v0 + H, u0:u0 + W]), at=[v0, u0, H, W], ramps=ramps, miss=miss, shape=V.shape, half=HALF, stretch=STR); print(OUT, V.shape, f"mean {V[V > 0].mean():.0f}, empty {np.mean(V == 0):.3f}", flush=True); return True
def read(OUT, TD, NEAR=float(os.environ.get("NEAR", 1.5))):   # the net's count less ours, each half voxel of the plane, for each ramp; NEAR: turns off our sheet that count
    Z = np.load(OUT + ".npz"); D, hh, ww = [int(v) for v in Z["shape"]]; n = len(Z["ramps"]); w1 = ww // n; s = float(Z["stretch"]); L = [list(map(int, l.split()[:7])) for t in glob.glob(TD + "/tiles*.tsv") for l in open(t) if l[0].isdigit()]; R = []
    for q in range(n):
        F = []
        for i, *_, z, y, x in L:
            f = f"{TD}/t{i:07d}.bin"
            if x // w1 != q or (x + 191) // w1 != q or not os.path.exists(f): continue
            b = np.fromfile(f, "u1"); E = 96 ** 3; p = b[:2 * E].view("<i2").reshape(96, 96, 96) / 2048.; w = b[2 * E:3 * E].reshape(96, 96, 96) / 255.; d = (z + 2 * np.arange(96) + 1 - D / 2) / s; g = np.exp(-.5 * (d / NEAR) ** 2) * (abs(d) < HALF - .5); W = w * g[:, None, None]; best = max(((np.abs((W * np.exp(2j * np.pi * (sg * p - d[:, None, None]))).sum(0) / np.maximum(W.sum(0), 1e-6)).mean(), sg) for sg in (1, -1)))
            e = best[1] * p - d[:, None, None]; F.append((y // 2, (x - q * w1) // 2, (W * e).sum(0) / np.maximum(W.sum(0), 1e-6), W.sum(0) / g.sum(), best[0]))
        M = np.zeros((hh // 2, w1 // 2)); K = np.zeros_like(M); left = list(range(len(F))); wm = np.outer(*[np.hanning(98)[1:-1] + .01] * 2)
        while left:   # the tile that overlaps most with what is laid, by a constant
            ov = [(K[F[i][0]:F[i][0] + 96, F[i][1]:F[i][1] + 96] > 0).sum() for i in left]; i = left.pop(int(np.argmax(ov))); y, x, m, w, r = F[i]; a = K[y:y + 96, x:x + 96]; g = a > 0; o = np.median((m - M[y:y + 96, x:x + 96] / np.maximum(a, 1e-9))[g]) if g.any() else np.median(m); M[y:y + 96, x:x + 96] += (m - o) * w * wm; K[y:y + 96, x:x + 96] += w * wm
        R.append(np.where(K > 0, M / np.maximum(K, 1e-9), np.nan)); c = [np.nanmedian(R[-1][:, int(a * w1 / 2):int((a + .2) * w1 / 2)]) for a in np.arange(0, 1, .2)]; print(os.path.basename(OUT), "climbs", Z["ramps"][q].tolist(), "| the net's count less ours by fifths:", np.round(np.array(c) - c[0], 2).tolist(), f"clear {np.mean([f[4] for f in F]):.2f}", flush=True)
    np.save(OUT + "-e.npy", np.stack(R).astype("f4"))
def counts(OUT, TD, W1=float(os.environ.get('BELL', .35))):   # for each ramp and each half turn of depth J in the block the net's count less the depth, on the block's grid of 2 pixels: E, and how sure (0 .. 1): C. Up to one constant a ramp
    Z = np.load(OUT + ".npz"); D, hh, ww = [int(v) for v in Z["shape"]]; n = len(Z["ramps"]); w1 = ww // n; s = float(Z["stretch"]); L = [list(map(int, l.split()[:7])) for t in glob.glob(TD + "/tiles*.tsv") for l in open(t) if l[0].isdigit()]; J = np.arange(-HALF + 1, HALF - .75, .5); RE, RC = [], []; wm = np.outer(*[np.hanning(26)[1:-1]] * 2) + .01
    for q in range(n):
        F = []
        for i, *_, z, y, x in L:
            f = f"{TD}/t{i:07d}.bin"
            if x // w1 != q or (x + 191) // w1 != q or not os.path.exists(f): continue
            b = np.fromfile(f, "u1"); E = 96 ** 3; p = b[:2 * E].view("<i2").reshape(96, 96, 96).astype("f4") / 2048; w = b[2 * E:3 * E].reshape(96, 96, 96).astype("f4") / 255 + .02; d = ((z + 2 * np.arange(96) + 1 - D / 2) / s).astype('f4'); bx = lambda a: a.reshape(len(a), 24, 4, 24, 4).mean((2, 4)); G = np.exp(-.5 * ((d - J[:, None]) / W1) ** 2); best = None
            for sg in (1, -1): e = sg * p - d[:, None, None]; t = lambda v: np.tensordot(G, bx(v), 1); K = t(w); m = t(w * e) / K; c = np.hypot(t(w * np.cos(2 * np.pi * e)), t(w * np.sin(2 * np.pi * e))) / K; best = max(best or (-1,), (c.mean(), sg, m, c * np.minimum(K / G.sum(1)[:, None, None] / .15, 1)), key=lambda v: v[0])
            F.append((y // 8, (x - q * w1) // 8, best[2], best[3]))
        M = np.zeros((len(J), hh // 8, w1 // 8)); K = np.zeros_like(M); N = np.zeros_like(M); left = list(range(len(F)))
        while left:   # (a constant for each tile, by what overlaps)
            ov = [(K[:, F[i][0]:F[i][0] + 24, F[i][1]:F[i][1] + 24] > 0).sum() for i in left]; i = left.pop(int(np.argmax(ov))); y, x, m, c = F[i]; k = (slice(None), slice(y, y + 24), slice(x, x + 24)); g = (K[k] > 0) & (c > .3); o = np.median((m - M[k] / np.maximum(K[k], 1e-9))[g]) if g.sum() > 50 else np.median(m); M[k] += (m - o) * c * wm; K[k] += c * wm; N[k] += wm
        RE.append(np.where(K > 1e-3, M / np.maximum(K, 1e-9), np.nan)); RC.append(K / np.maximum(N, 1e-9))
    return np.stack(RE).astype("f4"), np.stack(RC).astype("f4"), J
def climb(Z, W):   # each ramp's climb at the W columns of the block's grid
    u = (np.arange(W) + .5) / W; o = []
    for a, f0, f1 in Z["ramps"]: x = np.clip((u - f0) / max(f1 - f0, 1e-9), 0, 1); o.append(a * x * x * (3 - 2 * x))
    return np.array(o)
def onsheet(E, C, J, R, S):   # the answers on the same sheets of papyrus, however the surface was laid: our turn S[k] lies at depth S[k] - climb; the net's count there less ours, and how sure (the less sure of the two depths between)
    n, _, h, W = E.shape; o = np.full((n, len(S), h, W), np.nan, "f4"); c = np.zeros_like(o)
    for q in range(n):
        for k, t in enumerate(S): d = (t - R[q] - J[0]) / (J[1] - J[0]); a = np.clip(np.floor(d + 1e-6).astype(int), 0, len(J) - 2); f = (d - a).astype("f4"); w = np.arange(W); g = (d > -1e-6) & (d < len(J) - 1 + 1e-6); o[q, k] = np.where(g, (E[q][a, :, w] * (1 - f)[:, None] + E[q][a + 1, :, w] * f[:, None]).T - R[q], np.nan); c[q, k] = np.where(g, np.where(f < .01, C[q][a, :, w].T, np.where(f > .99, C[q][a + 1, :, w].T, np.minimum(C[q][a, :, w], C[q][a + 1, :, w]).T)), 0)
    return o, c
def verdict(DIR, N):   # the second control's rule (docs/unroll.md): our own sheet of papyrus, last fifth against first fifth: the step the net sees against the laid surface, for each climb put in
    A, B = [], []; m = lambda e, c: np.median(e[c > .5]) if (c > .5).sum() > 50 else np.nan
    for i in range(N):
        f = f"{DIR}/c{i}"
        if not os.path.exists(f + "-E.npz"):
            if not glob.glob(f + "-t/tiles*.tsv"): continue
            E, C, J = counts(f, f + "-t"); np.savez_compressed(f + "-E.npz", E=E, C=C, J=J)
        z = np.load(f + "-E.npz"); Z = np.load(f + ".npz"); a = Z["ramps"][:, 0]; W = z["E"].shape[-1]; e, c = onsheet(z["E"], z["C"], z["J"], climb(Z, W), [0]); x = np.array([m(e[q, 0][:, W * 4 // 5:], c[q, 0][:, W * 4 // 5:]) - m(e[q, 0][:, :W // 5], c[q, 0][:, :W // 5]) for q in range(len(a))]); A.append(np.nan_to_num(x, nan=9)); B.append(a); print(f"c{i} put in {a.tolist()} read {np.round(a + x, 2).tolist()}; clear {np.mean(c[0] > .5):.2f}", flush=True)
    A, B = np.array(A), np.array(B); w = abs(B) == 1; f = lambda t: [int((abs(A[:, q]) < t).sum()) for q in range(A.shape[1])]; none = (abs(A + B) < .35) & w; print(f"{len(A)} blocks, climbs {abs(B[0]).tolist()}\nold rule, within .25: {f(.25)}\nnew rule, nearest whole number right and not between .35 and .65: {f(.35)}; whole-sheet steps read as none: {int(none.sum())} of {int(w.sum())}; as laid, a step invented: {int((abs(A[:, 0]) > .65).sum())}; largest off {np.round(abs(A).max(0), 2).tolist()}")
def control(M, UMB, DIR, DOUBT, SEED, N, ZA, ZB, H=80, W=160):   # N blocks of good ground between heights ZA and ZB (cells), each as laid and with three steps put in
    S = Strip(M, UMB); r = np.random.default_rng(SEED); G = np.array(S.G[ST // 2::ST, ST // 2::ST]); g = S.g; D = np.loadtxt(DOUBT, skiprows=1)[:, 1:4] / (2 if os.environ.get("VOX") else 1); d, i = cKDTree(S.P[g]).query(D, distance_upper_bound=30); i = i[np.isfinite(d)]; bad = np.unique(np.c_[S.py[i], S.px[i]], axis=0) if len(i) else np.zeros((0, 2), int); B = cKDTree(bad * ST) if len(bad) else None; h, w = H // ST, W // ST; n = 0; print(len(bad), "doubtful places on the map"); took = []; OUT_ = [tuple(map(int, v.split(":"))) for v in os.environ.get("NOT", "").split()]   # blocks 2 cm apart, none in the heights NOT="ZA:ZB .." (cells)
    for _ in range(2000000):
        y, x = r.integers(0, g.shape[0] - h), r.integers(200, g.shape[1] - 200); k = (slice(y, y + h), slice(x, x + w))
        if not g[k].all() or not ZA < np.median(S.P[k][..., 0]) < ZB or (G[k] >= 2).mean() < .95 or (G[k] == 3).mean() < .5 or (B is not None and B.query([(y + h / 2) * ST, (x + w / 2) * ST])[0] < 267 + W / 2): continue
        if any(np.hypot(y - v, x - u) * ST * 4 * .018724 < 20 for v, u in took) or any(lo_ <= np.median(S.P[k][..., 0]) < hi_ for lo_, hi_ in OUT_): continue
        took.append((y, x)); sg = 1 if n % 2 else -1; print("block", n, "row", y * ST, "column", x * ST, "turn %.2f" % np.median(S.T[k]), "place", S.P[y + h // 2, x + w // 2].round().tolist(), flush=True)
        if not os.path.exists(f"{DIR}/c{n}.npz") and not make(S, f"{DIR}/c{n}", y * ST, x * ST, H, W, ((0., 0., 0.), (sg, .45, .55), (sg * .5, .45, .55), (sg, 1 / 3, 2 / 3))): continue
        n += 1
        if n == N: break
if __name__ == "__main__":
    if AV[1] == "make": make(Strip(AV[2], AV[3]), AV[4], *map(int, AV[5:9]), (tuple(map(float, AV[9:12])),) if len(AV) > 9 else ((0., 0., 0.),))
    elif AV[1] == "control": control(AV[2], AV[3], AV[4], AV[5], *map(int, AV[6:10]))
    elif AV[1] == "verdict": verdict(AV[2], int(AV[3]))
    else: read(AV[2], AV[3])
