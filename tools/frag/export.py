"""export.py SHT CRS OUTDIR NAME VOLUME [--min CM2 1] [--procs 12]: a .sht's sheets as tifxyz (x y z in the scan's full-resolution voxels, -1 where empty, a point every 5 voxels along the sheet: rows
follow z, columns x, by arc length on the sheet's smooth shape), filled.png, meta.json, sheets.tsv, overview.png, sorted through the stack. Where a sheet has no crossing with a band:
  170 the layer number field's own crossing with a weak band, within 3 voxels of the closed surface and in no other sheet
  210 a smooth surface over a hole no wider than 1.2 mm: a guess
   40 a hole left open (wider, or the filled point would come within 6 voxels of another sheet, or lie on the wrong side of one)
    0 outside; 90 as segmented."""
import sys, os, json, argparse, numpy as np, multiprocessing as mp
from PIL import Image, ImageDraw
from scipy import ndimage as N
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from tops import read; from look import crs
UM = float(os.environ.get("UM", 8.139)); VOX = UM * 1e-4; LEVEL = int(os.environ.get("LEVEL", 0)); UP = 1 << LEVEL   # UM: the voxel of the level that was read (LEVEL); the coordinates go out in the scan's own voxels, UP to one of these
def closed(Y, w):   # a smooth surface through what is there: from wide to narrow, then relaxed
    F = np.where(w, Y, 0).astype(np.float32); have = w.astype(np.float32); R = np.full(Y.shape, np.nan, np.float32)
    for s in (2, 4, 8, 16, 32, 64):
        a = N.gaussian_filter(have, s, truncate=3); m = np.isnan(R) & (a > .02); R[m] = (N.gaussian_filter(F, s, truncate=3) / np.maximum(a, 1e-6))[m]
        if not np.isnan(R).any(): break
    R[np.isnan(R)] = np.nanmedian(R); R[w] = Y[w]; h = ~w
    for _ in range(60): q = N.uniform_filter(R, 3); R[h] = q[h]
    return R
def near(l, y, other):   # on lines l the crossing nearest to y; other: only those of a sheet (OWN >= 0)
    K, I = (KO, IO) if other else (KA, None); q = l * 16384. + y; p = np.searchsorted(K, q); a, b = np.clip(p - 1, 0, len(K) - 1), np.clip(p, 0, len(K) - 1); c = np.where(np.abs(K[a] - q) <= np.abs(K[b] - q), a, b); return (c if I is None else I[c]), np.abs(K[c] - q)
def wrong(s, l, y):   # filled points of sheet s at height y on lines l: is one of the two crossings of other sheets next above or below on the side where that sheet does not lie?
    p = np.searchsorted(KO, l * 16384. + y); bad = np.zeros(len(l), bool)
    for d in (-2, -1, 0, 1):
        q = np.clip(p + d, 0, len(KO) - 1); o = OWN[IO[q]]; n = NET[s, o]; bad |= (LO_[q] == l) & (o != s) & ((n > 8) if d < 0 else (n < -8))   # NET[s, o]: lines with s above o (smaller y) less those below
    return bad
def one(s):
    k, i, j, y, b, at = S[s]; i0, i1, j0, j1 = max(i.min() - 4, 0), min(i.max() + 5, nz), max(j.min() - 4, 0), min(j.max() + 5, nx); sh = (i1 - i0, j1 - j0); Y = np.zeros(sh, np.float32); w = np.zeros(sh, bool); Y[i - i0, j - j0] = y; w[i - i0, j - j0] = True
    # what counts as inside: holes, and bays narrower than 12 lines
    p = np.pad(w, 12); c = N.distance_transform_edt(~p) <= 6; c = (N.distance_transform_edt(c) > 6)[12:-12, 12:-12] | w; ins = N.binary_fill_holes(c); R = closed(Y, w); T = np.where(w, 90, 0).astype(np.uint8); g = np.argwhere(ins & ~w); l = (g[:, 0] + i0).astype(np.int64) * nx + g[:, 1] + j0; r = R[g[:, 0], g[:, 1]]
    if len(g):
        n, d = near(l, r, False); ok = (d < 3) & (OWN[n] < 0); ok &= ~wrong(s, l, y_all[n]); u = g[ok]; R[u[:, 0], u[:, 1]] = y_all[n[ok]]; T[u[:, 0], u[:, 1]] = 170; w2 = T > 0; R = closed(R, w2); g = g[~ok]; l = l[~ok]; r = R[g[:, 0], g[:, 1]]
        wide = N.distance_transform_edt(np.pad(~w2, 1))[1:-1, 1:-1]; big = N.grey_dilation(np.where(wide > 18, 1, 0).astype(np.uint8), size=(37, 37)) > 0   # 18 lines of 4 voxels: .6 mm to the nearest point
        n, d = near(l, r, True); own = OWN[n] == s; bad = (d < 6) & ~own | wrong(s, l, r); q = big[g[:, 0], g[:, 1]] | bad; T[g[:, 0], g[:, 1]] = np.where(q, 40, 210)
    # to 5 voxels of arc length on the smooth shape
    G = N.gaussian_filter(closed(Y, w), 24); a = np.sqrt(1 + np.gradient(G, 4., axis=1) ** 2); u = np.cumsum(a, 1) * 4; mid = sh[1] // 2; u -= u[:, mid:mid + 1]; wz = w.sum(1); e = np.sqrt(1 + np.gradient(G, 4., axis=0) ** 2); v = np.cumsum((e * w).sum(1) / np.maximum(wz, 1) + (wz == 0)) * 4
    rv = np.arange(v[0], v[-1], 5.); ri = np.interp(rv, v, np.arange(sh[0])); cu = np.arange(np.floor(u.min() / 5), np.ceil(u.max() / 5) + 1) * 5; f = np.floor(ri).astype(int); f1 = np.minimum(f + 1, sh[0] - 1); t = (ri - f)[:, None]; U = u[f] * (1 - t) + u[f1] * t
    cj = np.stack([np.interp(cu, U[q], np.arange(sh[1]), left=-9, right=-9) for q in range(len(ri))]); ci = np.repeat(ri[:, None], len(cu), 1); out = cj < 0; cj = np.maximum(cj, 0); P = N.map_coordinates(R, [ci, cj], order=1); a0, b0 = np.floor(ci).astype(int), np.floor(cj).astype(int); a1, b1 = np.minimum(a0 + 1, sh[0] - 1), np.minimum(b0 + 1, sh[1] - 1)
    rank = np.zeros(256, np.uint8); rank[[90, 170, 210, 40, 0]] = [0, 1, 2, 3, 4]; C = np.array([90, 170, 210, 40, 0], np.uint8); q = np.maximum.reduce([rank[T[x, z]] for x, z in ((a0, b0), (a0, b1), (a1, b0), (a1, b1))]); q[out] = 4; T5 = C[q]; v5 = (T5 == 90) | (T5 == 170) | (T5 == 210)
    rr, cc = np.flatnonzero(v5.any(1)), np.flatnonzero(v5.any(0))
    if not len(rr): return None
    z_ = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1)); T5, v5 = T5[z_], v5[z_]; X = np.where(v5, cj[z_] * 4 + j0 * 4 + .5, -1).astype(np.float32); Z = np.where(v5, ci[z_] * 4 + z0 + i0 * 4 + .5, -1).astype(np.float32); Yo = np.where(v5, P[z_], -1).astype(np.float32)
    A = np.stack([X, Yo, Z], -1); q = v5[:-1, :-1] & v5[:-1, 1:] & v5[1:, :-1] & v5[1:, 1:]; ar = np.where(q, np.linalg.norm(np.cross(A[:-1, 1:] - A[:-1, :-1], A[1:, :-1] - A[:-1, :-1]), axis=-1), 0) * VOX ** 2
    if ar.sum() < MIN: return None
    d = f"{OUT}/tmp{s:04d}"; os.makedirs(d, exist_ok=True)
    for nm, im in (("x", X), ("y", Yo), ("z", Z)): Image.fromarray(np.where(im < 0, im, im * UP).astype(np.float32)).save(f"{d}/{nm}.tif", compression="tiff_adobe_deflate")
    Image.fromarray(T5).save(d + "/filled.png"); cl = {c: float(ar[T5[:-1, :-1] == c].sum()) for c in (90, 170, 210)}; hole = float((T5 == 40).sum()) * (5 * VOX) ** 2
    return dict(s=s, k=k, rows=T5.shape[0], cols=T5.shape[1], area=float(ar.sum()), c=cl, hole=hole, bb=[[float(q_[v5].min()) * UP for q_ in (X, Yo, Z)], [float(q_[v5].max()) * UP for q_ in (X, Yo, Z)]])
def stacked(ids, ks):   # ids of sheets from the first (small y) to the last: a sheet comes after all that lie above it on more lines than below; a cycle is opened at the sheet with the least lines against it
    o = IO; l = LO_; m = l[:-1] == l[1:]; a, b = OWN[o[:-1]][m], OWN[o[1:]][m]; n = len(S); C = np.bincount(a.astype(np.int64) * n + b, minlength=n * n).reshape(n, n); C = np.maximum(C - C.T, 0); left = list(ids); out = []; cyc = 0
    while left: q = np.array(left); w = C[np.ix_(q, q)].sum(0); f = np.flatnonzero(w == w.min()); cyc += w.min() > 0; i = min(f, key=lambda t: (ks[left[t]], left[t])); out.append(left.pop(i))
    return out, cyc
if __name__ == "__main__":
    q = argparse.ArgumentParser(); [q.add_argument(c) for c in ("sht", "crs", "out", "name", "volume")]; q.add_argument("--min", type=float, default=1); q.add_argument("--procs", type=int, default=12); q.add_argument("--order"); a = q.parse_args()
    z0, nz, nx, S = read(a.sht); OUT = a.out; MIN = a.min; os.makedirs(OUT, exist_ok=False); _, _, _, off, y_all, k_all, b_all, _ = crs(a.crs); line = np.repeat(np.arange(nz * nx), np.diff(off)); OWN = np.full(len(y_all), -1, np.int32)
    for s, t in enumerate(S): OWN[t[5]] = s
    KA = line * 16384. + y_all; IO = np.flatnonzero(OWN >= 0); KO = KA[IO]; LO_ = line[IO]; del line
    NET = np.zeros((len(S), len(S)), np.int64); o_ = OWN[IO]
    for d in (1, 2, 3, 4): m = LO_[:-d] == LO_[d:]; c = np.bincount(o_[:-d][m].astype(np.int64) * len(S) + o_[d:][m], minlength=len(S) ** 2).reshape(NET.shape); NET += c - c.T
    del o_
    with mp.get_context("fork").Pool(a.procs) as p: R = [r for r in p.map(one, range(len(S)), chunksize=1) if r]
    D_ = {r["s"]: r for r in R}; o_, cyc = stacked(list(D_), {s: r["k"] for s, r in D_.items()}); R = [D_[s] for s in o_]; print("named in stack order; cycles opened:", cyc); H = ["sheet", "layer", "rows", "cols", "area_cm2", "segmented", "weak_band", "filled_smooth", "hole_left_open", "x_min", "y_min", "z_min", "x_max", "y_max", "z_max"]; L = ["\t".join(H)]
    for n, r in enumerate(R):
        nm = "s%03d" % n; os.rename(f"{OUT}/tmp{r['s']:04d}", f"{OUT}/{nm}"); json.dump({"format": "tifxyz", "type": "seg", "uuid": f"{a.name}-{nm}", "scale": [0.2 / UP, 0.2 / UP], "bbox": r["bb"], "area_cm2": round(r["area"], 2), "layer": r["k"], "volume": a.volume, "level": 0, "voxel_um": UM / UP, "read_at_level": LEVEL}, open(f"{OUT}/{nm}/meta.json", "w"))
        L.append("\t".join([nm, str(r["k"]), str(r["rows"]), str(r["cols"])] + ["%.2f" % v for v in (r["area"], r["c"][90], r["c"][170], r["c"][210], r["hole"])] + ["%.0f" % v for v in r["bb"][0] + r["bb"][1]])); r["n"] = nm
    open(OUT + "/sheets.tsv", "w").write("\n".join(L) + "\n"); C = np.zeros((256, 3), np.uint8); C[90] = 205; C[170] = 90, 150, 255; C[210] = 255, 170, 60; C[40] = 200, 40, 40; T = []; f = 6
    for r in R:
        m = np.asarray(Image.open(f"{OUT}/{r['n']}/filled.png")); im = Image.fromarray(C[m]).resize((max(m.shape[1] // f, 1), max(m.shape[0] // f, 1)), Image.BOX); T.append((r, im))
    w, h = max(i.width for _, i in T) + 8, max(i.height for _, i in T) + 18; nc = max(1, int((len(T) * h / w * 1.4) ** .5)); O = Image.new("RGB", (nc * w, -(-len(T) // nc) * h), (24, 24, 24)); D = ImageDraw.Draw(O)
    for n, (r, im) in enumerate(T): x, y = n % nc * w, n // nc * h; O.paste(im, (x + 4, y + 14)); D.text((x + 4, y + 1), f"{r['n']} {r['area']:.1f}", fill=(230, 230, 230))
    O.save(OUT + "/overview-filled.png"); print(len(R), "sheets, %.1f cm2, of it as segmented %.1f, weak band %.1f, smooth %.1f; open holes %.1f" % tuple([sum(r["area"] for r in R)] + [sum(r["c"][c] for r in R) for c in (90, 170, 210)] + [sum(r["hole"] for r in R)]))
