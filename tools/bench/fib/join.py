"""join.py LINES.npz CT.u8 z0,y0,x0 NZ,NY,NX OUT.npz [cut MM]: joins ends of traced lines of one family that point at each other, on one layer by the scan between them (docs/fibre.md, section 5)
CT: the scan's box, its first corner at z0,y0,x0 (LINES' own voxels). OUT: pts, off, fam as in LINES, with the new points in between, join (True on those points), and what each join was taken for: jat (its middle), jf (length, step across layers, step along them, darkest spot, cost, the next best pair's cost, the two angles, contrast, the way's mean brightness, how far a layer followed freely from either end misses the other). With `cut MM`: MM are first taken out of the middle of every line over 6 mm, and the joiner is asked to find the pieces again"""
import os, sys, numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.spatial import cKDTree
LF, CF, O, N, OUT = sys.argv[1:6]; O = np.array([float(v) for v in O.split(",")]); N = tuple(int(v) for v in N.split(",")); CUT = float(sys.argv[7]) if len(sys.argv) > 7 else 0; VX = 9.4e-3; FAR = 2 / VX; H = 12
C = np.memmap(CF, "u1", "r", shape=N); F = np.load(LF); P, off, fam = F["pts"].astype("f4"), F["off"], F["fam"]; L = [P[a:b] for a, b in zip(off, off[1:])]; mate = None
if CUT:
    k = int(round(CUT / VX / 6)); Q, fm, mate = [], [], {}
    for p, f in zip(L, fam):
        if len(p) > 6 / VX / 6 and len(p) - k > 40: m = len(p) // 2; mate[(len(Q), 1)] = (len(Q) + 1, 0); mate[(len(Q) + 1, 0)] = (len(Q), 1); Q += [p[:m - k // 2], p[m + k - k // 2:]]; fm += [f, f]
        else: Q.append(p); fm.append(f)
    L, fam = Q, np.array(fm)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
# every line's two ends: place and the way out, over the last .45 mm
E = np.array([p[k] for p in L for k in (0, -1)], "f8"); T = unit(np.array([v for p in L for v in (p[0] - p[min(8, len(p) - 1)], p[-1] - p[max(-9, -len(p))])], "f8")); fe = np.repeat(fam, 2); ln = np.repeat(np.arange(len(L)), 2)
pr = cKDTree(E).query_pairs(FAR, output_type="ndarray"); i, j = pr.T; ok = (fe[i] == fe[j]) & (ln[i] != ln[j]); i, j = i[ok], j[ok]; d = np.linalg.norm(E[j] - E[i], axis=1); u = unit(E[j] - E[i]); ci, cj = (T[i] * u).sum(1), -(T[j] * u).sum(1); c30 = np.cos(np.deg2rad(30))
ok = ((d > 12) & (ci > c30) & (cj > c30)) | ((d <= 12) & ((T[i] * T[j]).sum(1) < -np.cos(np.deg2rad(40)))); i, j, d, u = i[ok], j[ok], d[ok], u[ok]; print(len(L), "lines;", len(i), "pairs of ends that point at each other")
def normal(p):   # across the layers: the scan's strongest change within .15 mm
    a = np.rint(p - O).astype(int); lo = np.maximum(a - 18, 0); hi = np.minimum(a + 19, N); b = np.asarray(C[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], "f4")
    if min(b.shape) < 12: return np.full(3, np.nan)
    g = np.stack([gaussian_filter(b, 1.5, order=o)[2:-2, 2:-2, 2:-2].ravel() for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]); w, v = np.linalg.eigh(g @ g.T); return v[:, 2]
ends = np.unique(np.r_[i, j]); NM = np.full((len(E), 3), np.nan); NM[ends] = [normal(E[e]) for e in ends] if len(ends) else NM[ends]
ni, nj = NM[i], NM[j]; nj = nj * np.where((ni * nj).sum(1) < 0, -1, 1)[:, None]; nb = unit(ni + nj)
ai, aj = np.arcsin(np.clip((T[i] * nb).sum(1), -1, 1)) - np.arcsin(np.clip((u * nb).sum(1), -1, 1)), np.arcsin(np.clip((T[j] * nb).sum(1), -1, 1)) + np.arcsin(np.clip((u * nb).sum(1), -1, 1)); h = np.abs(ai - aj) / 2 * d   # an arc leaves both ends to one side; a step to another layer to two
sb = unit(np.cross(u, nb)); side = np.abs((T[i] * sb).sum(1) - (T[j] * sb).sum(1) - 2 * (u * sb).sum(1)) / 2 * d   # the same along the layer: a neighbouring fibre, not a wrong turn
ok = np.isfinite(h) & (h <= np.maximum(4, .06 * d)); i, j, d, u, h, ni, nj, side = (v[ok] for v in (i, j, d, u, h, ni, nj, side)); B = np.zeros(len(i)); con = np.zeros(len(i)); mean = np.zeros(len(i)); miss = np.zeros(len(i)); way = []
for k in range(len(i)):   # the ribbon between them, and the brightest-at-its-darkest way through it
    m = max(int(np.ceil(d[k] / 3)), 2) + 1; t = np.linspace(0, 1, m)[:, None]; a, b, ta, tb = E[i[k]], E[j[k]], T[i[k]] * d[k], -T[j[k]] * d[k]; q = (2 * t ** 3 - 3 * t ** 2 + 1) * a + (t ** 3 - 2 * t ** 2 + t) * ta + (3 * t ** 2 - 2 * t ** 3) * b + (t ** 3 - t ** 2) * tb
    tg = unit(np.gradient(q, axis=0)); n = (1 - t) * ni[k] + t * nj[k]; n = unit(n - (n * tg).sum(1)[:, None] * tg); s = np.cross(tg, n); hh = np.arange(-H, H + 1); X = q[:, None, None] + n[:, None, None] * hh[None, :, None, None] + s[:, None, None] * np.array([-4, -2, 0, 2, 4])[None, None, :, None]
    I = map_coordinates(C, (X - O).reshape(-1, 3).T, order=1, mode="constant", output="f4").reshape(m, 2 * H + 1, 5).mean(2); lo, hi = np.percentile(I, [10, 90]); con[k] = hi - lo; I = (I - lo) / max(hi - lo, 8)
    W = np.full((m, 2 * H + 1), -9.); W[0, H - 2:H + 3] = I[0, H - 2:H + 3].max(); bk = np.zeros(W.shape, int)
    for r in range(1, m): c = np.stack([np.r_[-9, W[r - 1, :-1]], W[r - 1] + 1e-6, np.r_[W[r - 1, 1:], -9]]); a_ = c.argmax(0); bk[r] = a_ - 1; W[r] = np.minimum(c.max(0), I[r])
    e = H - 2 + W[-1, H - 2:H + 3].argmax(); B[k] = W[-1, e]; hs = [e]
    for r in range(m - 1, 0, -1): hs.append(hs[-1] + bk[r, hs[-1]])
    mean[k] = I[np.arange(m), hs[::-1]].mean()
    for Y in (I, I[::-1]):   # the brightest way from one end, .15 a voxel aside, its end free
        w = np.full(2 * H + 1, -99.); w[H - 1:H + 2] = Y[0, H - 1:H + 2]
        for r in range(1, m): w = np.maximum(w, np.maximum(np.r_[-99, w[:-1]], np.r_[w[1:], -99]) - .15) + Y[r]
        miss[k] = max(miss[k], abs(int(w.argmax()) - H))
    o = np.array(hs[::-1], "f8") - H; o -= np.linspace(o[0], o[-1], m); way.append(q + n * o[:, None])
cost = (h / 4) ** 2 + (side / 12) ** 2 + 4 * (1 - np.clip(B, 0, 1)) + d / 100; # which pairs are taken, by length: (up to so many voxels, darkest spot at least, a freely followed layer misses the other end by at most)
LIM = {"strict": ((32, .5, 12), (85, .7, 2)), "mid": ((32, .5, 12), (85, .5, 4), (150, .65, 4)), "short": ((85, .5, 12),), "loose": ((215, .5, 12),)}[os.environ.get("JOINS", "loose")]; good = np.zeros(len(d), bool)
for a, (top, b, ms) in zip((-1, *(q[0] for q in LIM)), LIM): good |= (d > a) & (d <= top) & (B >= b) & (miss <= ms); used = np.zeros(len(E), bool); J = []
for k in np.argsort(cost):
    if good[k] and not used[i[k]] and not used[j[k]]: used[i[k]] = used[j[k]] = True; J.append(k)
nxt = np.full((len(E), 2), np.inf)   # every end's two cheapest pairs: how clear was the choice
for k in np.argsort(-cost):
    if good[k]:
        for x in (i[k], j[k]): nxt[x] = cost[k], nxt[x, 0]
an = lambda x, w: np.degrees(np.arccos(np.clip((T[x] * w).sum(1), -1, 1))); JF = np.stack([d, h, side, B, cost, np.minimum(np.where(nxt[i, 0] < cost, nxt[i, 0], nxt[i, 1]), np.where(nxt[j, 0] < cost, nxt[j, 0], nxt[j, 1])), an(i, u), an(j, -u), con, mean, miss], 1)[J] if J else np.zeros((0, 11)); JA = np.array([way[k][len(way[k]) // 2] for k in J]).reshape(-1, 3)
print(f"{len(J)} joins, middle length {np.median(d[J]) * VX if J else 0:.2f} mm")
if mate is not None:
    a = {(int(ln[x]), int(x % 2)): (int(ln[y]), int(y % 2)) for k in J for x, y in ((i[k], j[k]), (j[k], i[k]))}; r = sum(a.get(k) == v for k, v in mate.items()); w = sum(k in a and a[k] != v for k, v in mate.items()); print(f"cut ends {len(mate)}: found again {r / len(mate):.3f}, joined to another {w / len(mate):.3f}, left open {1 - (r + w) / len(mate):.3f}")
nx = {}
for k in J: nx[int(i[k])] = (int(j[k]), way[k]); nx[int(j[k])] = (int(i[k]), way[k][::-1])
pts, of, fo, jo, seen = [], [0], [], [], np.zeros(len(L), bool)
def walk(l, e):   # from line l going out at its end e
    o = []
    while True:
        o.append((l, e)); seen[l] = True; x = 2 * l + e
        if x not in nx or seen[ln[nx[x][0]]]: return o
        y = nx[x][0]; l, e = int(ln[y]), 1 - y % 2
for l in range(len(L)):
    if seen[l]: continue
    st = (l, 1); b, c = l, 0; back = {l}   # to one end of the chain first
    while 2 * b + c in nx and int(ln[nx[2 * b + c][0]]) not in back: y = nx[2 * b + c][0]; b, c = int(ln[y]), 1 - y % 2; back.add(b)
    ch = walk(b, 1 - c); p, z = [], []; short = False
    for n, (a, e) in enumerate(ch):
        q = L[a] if e else L[a][::-1]; p.append(q); z.append(np.zeros(len(q), bool)); z[-1][0] = short; short = False
        if n + 1 < len(ch): g = nx[2 * a + e][1]; g = g[np.arange(0, len(g), 2)][1:]; g = g[np.linalg.norm(g - L[ch[n + 1][0]][0 if ch[n + 1][1] else -1], axis=1) > 3]; p.append(g.astype("f4")); z.append(np.ones(len(g), bool)); short = not len(g)   # (too short for a point of its own: the next line's first is marked)
    pts.append(np.concatenate(p)); jo.append(np.concatenate(z)); of.append(of[-1] + len(pts[-1])); fo.append(fam[l])
np.savez_compressed(OUT, pts=np.concatenate(pts).astype("f4"), off=np.array(of), fam=np.array(fo), join=np.concatenate(jo), jat=JA, jf=JF); ll = lambda o, f, a: np.diff(o)[f == a] * 6 * VX; oo = np.r_[0, np.cumsum([len(p) for p in L])]
for a in "HV":
    m = [np.sort(v)[np.searchsorted(np.cumsum(np.sort(v)), v.sum() / 2)] if len(v) else 0 for v in (ll(oo, fam, a), ll(np.array(of), np.array(fo), a))]; print(a, f"weighted middle length {m[0]:.2f} -> {m[1]:.2f} mm")
