"""flatjudge.py DIR DEPTH LINES.npz F3.npz PUB UMB MAP.json [--from C] [--cut]: lines read on the flat picture (flatlines.py) against a 3D net's (F3: P z y x in our scan, off), docs/fibre.md, 13
PUB: published hand-followed windings (contest/versus.py get), for judging only; UMB: the scroll's middle; MAP: their scan to ours, 3 x 4. --from: columns before C chose the depth and are left out. --joined: the flat lines joined over their breaks. --cut: the flat lines cut at bridged ground, on nothing and where the grey is lost"""
import sys, os, re, json, numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contest"))
MM = .009362; rng = np.random.default_rng(1)
class Ground:
    def __init__(s, D, UMB):
        Z = np.load(D + "/ground.npz"); s.X = Z["X"]; s.g = Z["g"]; s.air = Z["air"]; s.h, s.w = s.X.shape[:2]; from flatdraw import normals; s.N = normals(s.X); s.C = np.array([[float(v) for v in l.split()[:3]] for l in open(UMB) if re.match(r"^[\d. ]+$", l.strip()) and len(l.split()) >= 3]); s.C = s.C[np.argsort(s.C[:, 0])]
        k = np.isfinite(s.X[..., 0]); s.at = np.flatnonzero(k); s.t = cKDTree(s.X.reshape(-1, 3)[s.at])
    def ang(s, p): return np.arctan2(p[..., 1] - np.interp(p[..., 0], s.C[:, 0], s.C[:, 1]), p[..., 2] - np.interp(p[..., 0], s.C[:, 0], s.C[:, 2])) / (2 * np.pi)
    def lift(s, r, c):   # places (rows, columns, fractions) -> z y x
        r = np.clip(r, 0, s.h - 1.001); c = np.clip(c, 0, s.w - 1.001); i, j = r.astype(int), c.astype(int); f, g = (r - i)[:, None], (c - j)[:, None]; return (s.X[i, j] * (1 - f) + s.X[i + 1, j] * f) * (1 - g) + (s.X[i, j + 1] * (1 - f) + s.X[i + 1, j + 1] * f) * g
    def lay(s, P, far=12):   # z y x -> the strip's nearest place: row, column, height over it
        d, i = s.t.query(P, distance_upper_bound=far, workers=4); o = np.isfinite(d); k = s.at[np.where(o, i, 0)]; r, c = k // s.w, k % s.w; v = P - s.X[r, c]; n = (v * s.N[r, c]).sum(1); return np.where(o, r, -1), np.where(o, c, -1), np.where(o, n, np.nan)
class Pub:   # the published windings as one number: winding + part of the turn
    def __init__(s, D, G, M, names=r"w0(2[4-9]|3\d|4[01])"):
        from versus import tif, unwind; P, N, T = [], [], []; F = []
        for n in sorted((d for d in os.listdir(D) if re.search(names, d)), key=lambda d: re.search(r"w0\d\d", d)[0]):
            A = np.stack([tif(f"{D}/{n}/{c}.tif") for c in "zyx"], -1).astype("f8"); ok = (A > 0).all(-1); A = np.where(ok[..., None], A, np.nan) @ M[:, :3].T + M[:, 3]; w = int(re.search(r"w(0\d\d)", n)[1]); B = np.full((2 * A.shape[0] - 1, 2 * A.shape[1] - 1, 3), np.nan); B[::2, ::2] = A; B[1::2, ::2] = (A[1:] + A[:-1]) / 2; B[:, 1::2] = (B[:, 2::2] + B[:, :-2:2]) / 2
            U = unwind(G.ang(B)); du = np.gradient(B, axis=1); dv = np.gradient(B, axis=0); q = np.cross(du, dv); q /= np.linalg.norm(q, axis=-1, keepdims=True); k = np.isfinite(U) & np.isfinite(q).all(-1); m = np.nanmean(np.where(k, U, np.nan), 0); c = np.flatnonzero(np.isfinite(m)); F.append((w, min(m[c[0]], m[c[-1]]), m[c[0]] < m[c[-1]], abs(m[c[-1]] - m[c[0]]))); P.append(B[k]); N.append(q[k]); T.append((w, U[k]))
        s.first = F; up = np.sign(sum(1 if f[2] else -1 for f in F)); s.up = up   # (does the angle grow along a winding as they were followed? only the numbers' sense hangs on it)
        ph = np.angle(np.mean(np.exp(2j * np.pi * np.array([f[1] for f in F])))) / (2 * np.pi); s.part = [(f[0], round((f[1] - ph + .5) % 1 - .5, 2), round(f[3], 2)) for f in F]; s.P = np.concatenate(P); s.N = np.concatenate(N); s.t = cKDTree(s.P); s.sense = None; s.T = [np.concatenate([np.full(len(u), w + 0.) for w, u in T]), np.concatenate([u - np.rint(f[1] - ph) for (w, u), f in zip(T, F)])]
    def say(s, P, G, sense, um=40):   # the absolute turn at points: whole number + the point's own angle; nan: no winding within um across
        d, i = s.t.query(P, distance_upper_bound=25, workers=4); o = np.isfinite(d); i = np.where(o, i, 0); v = P - s.P[i]; n = abs((v * s.N[i]).sum(1)); lat = np.sqrt(np.maximum((v ** 2).sum(1) - n ** 2, 0)); o &= (n * MM * 1000 < um) & (lat < 14); return np.where(o, s.T[0][i] * sense + s.T[1][i], np.nan)
def runs(T, a, dx):   # T: absolute turn at the points of one line (nan: none), a: the line's own angle unwound; dx mm between points -> stretches of 1 mm and more on one number, [(number, first point, last point)], judged points
    k = np.flatnonzero(np.isfinite(T)); n = max(3, int(round(1 / dx)))
    if len(k) < n: return [], len(k)
    q = np.rint(T[k] - a[k]).astype(int); return [(q[r[0]], k[r[0]], k[r[-1]]) for r in np.split(np.arange(len(k)), np.flatnonzero(np.diff(q)) + 1) if len(r) >= n], len(k)
def steps(T, a, dx, cut=None):   # wrong steps that hold 1 mm on both sides, judged length; cut: takes the points where the line goes over
    L, n = runs(T, a, dx); w = [(x[2] + y[1] + 1) // 2 for x, y in zip(L, L[1:]) if x[0] != y[0]]
    if cut is not None: cut += w
    return len(w), n * dx
def even(p, st):   # a line [n, k] at even steps st along its first dims in mm given by l
    l, q = p; s = np.arange(0, l[-1], st); return np.stack([np.interp(s, l, q[:, j]) for j in range(q.shape[1])], 1)
def boot(f, B, n=200):   # B: block of each row; f(index) -> figure; its spread over drawn blocks
    u, i = np.unique(B, return_inverse=True); o = np.argsort(i, kind="stable"); a = np.searchsorted(i[o], np.arange(len(u) + 1)); return float(np.nanstd([f(np.concatenate([o[a[k]:a[k + 1]] for k in rng.integers(0, len(u), len(u))])) for _ in range(n)]))
def arc(X): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))] * MM
def flat(G, f, c0=0, joined=False):   # flatlines.py's lines at every .075 mm: [n, 4] row, column, width, 1 in a break; joined: whole chains, straight across their breaks
    Z = dict(np.load(f)); off = Z["off"]; O = []; S = []; n = len(off) - 1; nx = np.full(n, -1); pr = np.full(n, -1); get = lambda i: Z["P"][off[i]:off[i + 1]].astype("f8")
    T_, M_ = bool(Z["turn"]) if "turn" in Z else False, bool(Z["mirror"]) if "mirror" in Z else False
    def home(x, y, w_, g): return np.stack([h * 8 - 1 - x * 8, (w * 8 - 1 - y if M_ else y)], 1) / 8 if T_ else np.stack([y / 8, (w * 8 - 1 - x * 8) / 8 if M_ else x], 1)   # picture (x in strip cells) -> strip row, column
    h, w = G.h, G.w
    if joined:
        for p, e, q, g in Z["J"]:
            if e == g: continue
            a, b = (p, q) if e == 1 else (q, p); nx[a] = b; pr[b] = a
    for i in np.flatnonzero(pr < 0) if joined else np.flatnonzero(Z["good"]):
        L = [i]
        while nx[L[-1]] >= 0: L.append(nx[L[-1]])
        if not any(Z["good"][k] for k in L): continue
        q = [get(k) for k in L]; p = np.concatenate(q); br = [(x[-1, 0] / 8, y[0, 0] / 8) for x, y in zip(q, q[1:])]; p = p[np.argsort(p[:, 0], kind="stable")]; p = p[np.r_[True, np.diff(p[:, 0]) > 0]]
        x = np.arange(np.ceil(p[0, 0] / 8), p[-1, 0] / 8 + 1e-6)
        if len(x) < 5: continue
        g = np.zeros(len(x)); [g.__setitem__((x > u) & (x < v), 1) for u, v in br]; v = np.interp(x, p[:, 0] / 8, p[:, 1]); wd = np.interp(x, p[:, 0] / 8, p[:, 2]); o = np.c_[home(x, v, wd, g), wd, g]; o = o[o[:, 1] >= c0]
        if len(o) > 4: O.append(o); S.append(i)
    return O, np.array(S), Z
class Lines:   # lines as one table: X z y x, r c the place on the strip (-1: not on it), id; own angle unwound
    def __init__(s, G, X, rc=None):
        s.off = np.r_[0, np.cumsum([len(x) for x in X])]; s.X = np.concatenate(X); s.id = np.repeat(np.arange(len(X)), np.diff(s.off)); d = np.linalg.norm(np.diff(s.X, axis=0, prepend=s.X[:1]), axis=1) * MM; d[s.off[:-1]] = 0; s.d = d; s.len = np.bincount(s.id, d, len(X)); a = G.ang(s.X); e = np.diff(a, prepend=a[:1]); e -= np.rint(e); e[s.off[:-1]] = 0; a0 = np.repeat(a[s.off[:-1]], np.diff(s.off)); c = np.cumsum(e); s.a = a0 + c - np.repeat(c[s.off[:-1]], np.diff(s.off)); s.round = np.array([np.ptp(s.a[i:j]) if j > i else 0 for i, j in zip(s.off, s.off[1:])]); s.rc = rc
    def __len__(s): return len(s.off) - 1
def wrong(G, L, T):   # by line: wrong steps, judged mm
    o = np.zeros((len(L), 2)); dx = np.bincount(L.id, L.d, len(L)) / np.maximum(np.diff(L.off) - 1, 1)
    part = np.zeros(len(L.X), int)
    for i, (a, b) in enumerate(zip(L.off, L.off[1:])): c = []; o[i] = steps(T[a:b], L.a[a:b], max(dx[i], 1e-3), c); part[a + np.array(c, int)] = 1
    part = np.cumsum(part) + L.id; L.true = np.bincount(part, L.d)[part]; return o   # .true: at every point the length of the piece round it that stays on its sheet
CL = [0, 2, 5, 10, 20, 50, 1e9]
def table(t, L, W, B):   # wrong steps by the line's length
    r = lambda k: W[k, 0].sum() / max(W[k, 1].sum() / 10, 1e-9); k = np.arange(len(L)); print(f"{t}: {len(L)} lines, {L.len.sum() / 1000:.1f} m, judged {W[:, 1].sum() / 1000:.1f} m, wrong steps {W[:, 0].sum():.0f}: {r(k):.4f} +- {boot(r, B):.4f} a cm")
    for a, b in zip(CL, CL[1:]):
        k = np.flatnonzero((L.len >= a) & (L.len < b) & (W[:, 1] > .6 * L.len)); f = lambda q: (W[q, 0] > 0).mean()
        if len(k) > 4: print(f"   {a:g} to {b:g} mm: {len(k)} lines, with a wrong step {f(k):.3f} +- {boot(lambda q: f(k[q]), B[k]):.3f}, a cm {r(k):.4f}")
    k = np.flatnonzero((L.len >= 10) & (W[:, 1] > .6 * L.len))
    if len(k) > 4: f = lambda q: (W[k[q], 0] > 0).mean(); print(f"   10 mm and more: {len(k)} lines, with a wrong step {f(np.arange(len(k))):.3f} +- {boot(f, B[k]):.3f}")
def block(G, L): m = (L.off[:-1] + L.off[1:]) // 2; X = L.X[m]; return np.floor(X[:, 0] / 1068) * 1000 + np.floor(np.linalg.norm(X[:, 1:] - np.nanmean(G.X[..., 1:], (0, 1)), axis=1) / 107)   # 1 cm up the scroll by 1 mm outwards, all round
if __name__ == "__main__":
    A = sys.argv; op = lambda k, d=None: A[A.index(k) + 1] if k in A else d; D, E, F2, F3, PUB, UMB, MP = A[1:8]; c0 = int(op("--from", 0)); C1 = int(op("--to", 1 << 30)); G = Ground(D, UMB); M = json.load(open(MP)); M = np.array(M["PHerc0139"]["20250728140407"]["20261223220525"]) if "PHerc0139" in M else np.array(M); P = Pub(PUB, G, M); C1 = min(C1, G.w)
    JO = "--joined" in A; rc, no, Z = flat(G, F2, c0, JO); f2 = Lines(G, [G.lift(q[:, 0], q[:, 1]) for q in rc], np.concatenate(rc)); print(len(f2), "flat lines" + (", joined over their breaks; in breaks %.2f of their way" % f2.rc[:, 3].mean() if JO else ""))
    if "--cut" in A:
        I = np.memmap(f"{D}/pic{E}.u8", "u1", "r", shape=(G.h * 8, G.w * 8)); r, c = f2.rc[:, 0], f2.rc[:, 1]; i, j = np.clip(np.rint(r).astype(int), 0, G.h - 1), c.astype(int); y, x = np.clip(np.rint(r * 8).astype(int), 0, G.h * 8 - 1), np.minimum((c * 8).astype(int), G.w * 8 - 1); gr = np.mean([I[np.clip(y + a, 0, G.h * 8 - 1), np.minimum(x + b, G.w * 8 - 1)].astype("f4") for a in (-3, 0, 3) for b in (0, 3, 6)], 0); pa = np.median(np.asarray(I[4::8, 4::8])[(G.g == 3)]); ai = np.median(np.asarray(I[4::8, 4::8])[(G.air > 0) & (np.asarray(I[4::8, 4::8]) > 0)]); gr = np.where(f2.rc[:, 3] > 0, 255, gr); bad = (G.g[i, j] < 2) | (G.air[i, j] > 0) | (gr < (pa + ai) / 2); print(f"papyrus {pa:.0f}, air {ai:.0f}; bridged {(G.g[i, j] < 2).mean():.3f}, on nothing {(G.air[i, j] > 0).mean():.3f}, grey lost {(gr < (pa + ai) / 2).mean():.3f} of the way"); R = []
        for a, b in zip(f2.off, f2.off[1:]):
            q = np.arange(a, b)[~bad[a:b]]
            for s in np.split(q, np.flatnonzero(np.diff(q) > 1) + 1):
                if len(s) > 5: R.append(f2.rc[s])
        f2 = Lines(G, [G.lift(q[:, 0], q[:, 1]) for q in R], np.concatenate(R)); print(len(f2), "after the cuts")
    z = np.load(F3); X = []; zP, zo = z["P"], z["off"]
    for a, b in zip(zo, zo[1:]):
        p = zP[a:b].astype("f8"); l = arc(p)
        if l[-1] >= .39: X.append(even((l, p), .075))
    f3 = Lines(G, X); r, c, n = G.lay(f3.X); k = abs(n) < 6; n0 = float(np.median(n[k])); on = (abs(n - n0) < 4.5) & (c >= c0) & (c < C1); m = np.bincount(f3.id, on, len(f3)) * .075 >= .39; X = [f3.X[a:b] for a, b, q in zip(f3.off, f3.off[1:], m) if q]; f3 = Lines(G, X); r, c, n = G.lay(f3.X); on = (abs(n - n0) < 4.5) & (c >= c0) & (c < C1); print(f"{len(f3)} lines of the 3D net on the strip, {on.mean():.2f} of their way; they lie {n0:+.1f} voxels over it")
    # step 1
    R2, R3 = np.full((G.h, G.w), -1), np.full((G.h, G.w), -1); i2, j2 = np.rint(f2.rc[:, 0]).astype(int), f2.rc[:, 1].astype(int); o = np.argsort(f2.len[f2.id], kind="stable"); [R2.__setitem__((np.clip(i2[o] + s, 0, G.h - 1), j2[o]), f2.id[o]) for s in (-1, 1, 0)]; q = np.flatnonzero(on); o = q[np.argsort(f3.len[f3.id[q]], kind="stable")]; R3[r[o], c[o]] = f3.id[o]; area = (C1 - c0) * G.h * (8 * MM / 10) ** 2; way2 = f2.len.sum() / 10 / area; way3 = f3.d[on].sum() / 10 / area
    print(f"way a cm2 of strip: flat {way2:.1f} cm, 3D {way3:.1f}; once round and more: {(f2.round >= 1).sum()} and {(f3.round >= 1).sum()}; the longest {np.sort(f2.len)[-3:].round(0)} and {np.sort(f3.len)[-3:].round(0)} mm")
    for t, L, w in (("flat", f2, f2.len), ("3D", f3, f3.len)): s = np.sort(w); print(f"   {t}: middle by number {np.median(s):.2f} mm, by way {s[np.searchsorted(np.cumsum(s), s.sum() / 2)]:.1f}, a tenth of the way in lines over {s[np.searchsorted(np.cumsum(s), .9 * s.sum())]:.1f}")
    # step 2
    T2, T3 = P.say(f2.X, G, -1), P.say(f3.X, G, -1); W2, W3 = wrong(G, f2, T2), wrong(G, f3, T3); table("flat lines", f2, W2, block(G, f2)); table("3D lines", f3, W3, block(G, f3)); s = np.repeat(f2.rc[f2.off[:-1], 0], np.diff(f2.off)); q = Lines(G, np.split(G.lift(s, f2.rc[:, 1]), f2.off[1:-1])); q.len = f2.len; table("the strip itself, along rows at the same places", q, wrong(G, q, P.say(q.X, G, -1)), block(G, q))
    P2, P3 = np.full((G.h, G.w), -1), np.full((G.h, G.w), -1); o = np.argsort(f2.len[f2.id], kind="stable"); [P2.__setitem__((np.clip(i2[o] + s, 0, G.h - 1), j2[o]), o) for s in (-1, 1, 0)]; q = np.flatnonzero(on); o = q[np.argsort(f3.len[f3.id[q]], kind="stable")]; P3[r[o], c[o]] = o; y, x = np.nonzero((P2 >= 0) & (P3 >= 0)); bl = y // 134 * 100 + x // 820
    for t, a, b in (("whole lines", f2.len[f2.id[P2[y, x]]], f3.len[f3.id[P3[y, x]]]), ("cut where they leave their sheet", f2.true[P2[y, x]], f3.true[P3[y, x]])):
        f = lambda u, p: (lambda k: np.percentile(u[k], p)); print(f"at {len(y)} common places, {t}: flat middle {np.median(a):.1f} +- {boot(f(a, 50), bl, 100):.1f} mm, longest tenth {np.percentile(a, 90):.1f} +- {boot(f(a, 90), bl, 100):.1f}; 3D {np.median(b):.1f} +- {boot(f(b, 50), bl, 100):.1f}, {np.percentile(b, 90):.1f} +- {boot(f(b, 90), bl, 100):.1f}; ratio {np.median(a) / np.median(b):.2f} +- {boot(lambda k: np.median(a[k]) / np.median(b[k]), bl, 100):.2f}, {np.percentile(a, 90) / np.percentile(b, 90):.2f} +- {boot(lambda k: np.percentile(a[k], 90) / np.percentile(b[k], 90), bl, 100):.2f}")
    # the 3D net's word: 3.6 mm further along its line
    st = 48; K = np.arange(len(f3.X) - st); K = K[(f3.id[K] == f3.id[K + st]) & on[K] & (R2[np.maximum(r[K], 0), np.maximum(c[K], 0)] >= 0)][::7]; me = R2[r[K], c[K]]; to = f3.X[K + st]; u = np.sign(-(f3.a[K + st] - f3.a[K])); col = c[K] + (u * 48).astype(int); ok = (col >= c0) & (col < C1); a, b = f2.off[me], f2.off[me + 1]; cc = f2.rc[:, 1].astype(int); at = a + col - cc[a]; ok &= (at >= a) & (at < b) & (col >= cc[a]); K, me, to, at = K[ok], me[ok], to[ok], at[ok]; v = to - f2.X[at]; N = G.N[np.clip(np.rint(f2.rc[at, 0]).astype(int), 0, G.h - 1), cc[at]]; dn = (v * N).sum(1) - n0; dz = np.sqrt(np.maximum((v ** 2).sum(1) - (dn + n0) ** 2, 0)) * MM; e = f2.id[at]; print(f"the 3D net's lines beside it, 3.6 mm on ({len(K)} places): over half a sheet off in depth {(abs(dn) > 7).mean():.3f} +- {boot(lambda q: (abs(dn[q]) > 7).mean(), block(G, f2)[e], 100):.3f}; on the sheet but over .3 mm aside {((abs(dn) <= 7) & (dz > .3)).mean():.3f}")
    # joins
    ix = {int(k): i for i, k in enumerate(no)}; g = []
    if "--cut" not in A and not JO:
        def end(l, e): a, b = f2.off[l], f2.off[l + 1]; w = T2[a:b][:14] if e == 0 else T2[a:b][-14:]; return np.nanmedian(w) if np.isfinite(w).sum() > 6 else np.nan
        for (p, e0, q, e1), s in zip(Z["J"], Z["js"]):   # (the turn just before the break and just after)
            if p in ix and q in ix: g.append((abs(end(ix[p], e0) - end(ix[q], e1)), s[0], s[1]))
        g = np.array(g).reshape(-1, 3); k = np.isfinite(g[:, 0]); g[k, 0] = g[k, 0] > .5; print(f"joins over breaks: {len(g)}, judged {k.sum()}, to another sheet {g[k, 0].mean():.3f} +- {np.sqrt(g[k, 0].mean() * (1 - g[k, 0].mean()) / max(k.sum(), 1)):.3f}")
