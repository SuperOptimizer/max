"""sheetcut.py O UMB OUT NAME VOLUME [--min 1] [--um 7.91] [--procs 12]: single sheets out of a strip (lay.sh's O.xyz.f4, .g.u8 after geomark.sh) that was solved and laid as an open band (openj.py), for a scroll whose sense of winding is not settled. A sheet is a stretch of followed ground (grades 3 and 2: what geocheck calls impossible and what lies on air is bridged by then) that hangs together over at least .4 mm, does not jump (a node's step over 1.75 of the usual one) and does not cross the cut behind the centre line: so it is shorter than a turn and holds for either sense. Small holes in it are closed with the laying's own bridges.
OUT/sNNN: x.tif y.tif z.tif (tifxyz, voxels of the scan, -1: nothing), filled.png (90 trusted, 170 likely, 210 a small hole closed, 40 a hole left open, 0 outside), ct.jpg (the scan on it), meta.json; sheets.tsv; overview-filled.png. Named by size, the largest first: no order and no turn is claimed. All are seen from the core, z growing downwards
   sheetcut.py versus A B: two such folders against each other: how much of each lies on the other, sheet by sheet"""
import sys, os, json, argparse, numpy as np
from PIL import Image, ImageDraw; Image.MAX_IMAGE_PIXELS = None
from multiprocessing import get_context
from scipy import ndimage as nd
def load(d):
    R = [l.split("\t")[0] for l in open(d + "/sheets.tsv").read().split("\n")[1:] if l]; return R, [np.stack([np.asarray(Image.open(f"{d}/{s}/{c}.tif")) for c in "zyx"], -1) for s in R], [np.asarray(Image.open(f"{d}/{s}/filled.png")) for s in R]
def versus(A, B):
    from scipy.spatial import cKDTree
    a, b = load(A), load(B); P = [[x[(f == 90) | (f == 170)] for x, f in zip(q[1], q[2])] for q in (a, b)]
    for u, v, nm in ((P[0], P[1], "the first's on the second"), (P[1], P[0], "the second's on the first")):
        T = cKDTree(np.concatenate(v)); of = np.repeat(np.arange(len(v)), [len(x) for x in v]); tot = near = one = 0; dd = []; low = []
        for x in u: d, j = T.query(x, workers=8); g = d < 8; c = np.bincount(of[j[g]], minlength=len(v)); tot += len(x); near += g.sum(); one += c.max(); dd.append(d[g][::50]); low.append((g.mean(), len(x)))
        dd = np.concatenate(dd); print(f"{nm}: {len(u)} sheets, {tot} points; within 8 voxels of a point there {near / tot:.4f}, on the one sheet that holds most of it {one / tot:.4f}; distance to the nearest point median {np.median(dd):.2f}, 99 % {np.quantile(dd, .99):.2f} voxels; sheets under .9 found: {sum(l[0] < .9 for l in low)}, holding {sum(l[1] for l in low if l[0] < .9) / tot:.4f}")
def steps(x, ax): p, q = [(slice(None),) * ax + (s,) for s in (slice(None, -1), slice(1, None))]; return p, q, np.linalg.norm(x[q] - x[p], axis=-1)
def cutup(O, UMB, mn, mm):
    h, w, _, _, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); U = np.loadtxt(UMB); m = np.zeros((h, w), bool); W = 4096; f = 0
    for a in range(0, w, W):   # what may not hang together: a jump, or the cut behind the centre
        b = min(a + W + 1, w); x = np.asarray(X[:, a:b]).astype("f4"); g = np.asarray(G[:, a:b]) >= 2; f += int(g[:, :W].sum()); g &= np.isfinite(x[..., 0]); x = np.where(g[..., None], x, 0); z = x[..., 0] * 2; dy = x[..., 1] * 2 - np.interp(z, U[:, 0], U[:, 1]); dx = x[..., 2] * 2 - np.interp(z, U[:, 0], U[:, 2]); side = np.where(dx < 0, np.sign(dy), 0); bad = np.zeros_like(g)
        for ax in (0, 1): p, q, d = steps(x, ax); e = g[p] & g[q] & ((d > 1.75 * Q) | (side[p] * side[q] < 0)); bad[p] |= e; bad[q] |= e
        m[:, a:min(a + W, w)] = (g & ~bad)[:, :W]
    core = nd.binary_erosion(m, nd.generate_binary_structure(2, 1), iterations=3); lab, n = nd.label(core); L = np.zeros((h, w), "i4")   # a neck under .4 mm wide holds nothing together
    for a in range(0, w, W): a0, b0 = max(a - 8, 0), min(a + W + 8, w); d, (i, j) = nd.distance_transform_edt(lab[:, a0:b0] == 0, return_indices=True); q = np.where((d <= 5) & m[:, a0:b0], lab[:, a0:b0][i, j], 0); L[:, a:min(a + W, w)] = q[:, a - a0:a - a0 + min(W, w - a)]
    A = np.bincount(L.ravel(), minlength=n + 1) * mm * mm / 100; A[0] = 0; keep = [int(i) for i in np.argsort(-A) if A[i] >= mn]; print(f"{h} x {w} nodes of {mm:.3f} mm; followed ground {f * mm * mm / 100:.0f} cm2, in pieces {A.sum():.0f}, in {len(keep)} pieces of {mn:g} cm2 and over {A[keep].sum():.0f}", flush=True); return h, w, Q, L, nd.find_objects(L), keep
def one(q):
    n, i, b = q; s = tuple(slice(max(v.start - 2, 0), min(v.stop + 2, t)) for v, t in zip(b, (h, w))); k = L[s] == i; g = np.array(np.memmap(O + ".g.u8", "u1", "r", shape=(h, w))[s]); x = np.array(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[s]); ct = np.array(np.memmap(O + ".ct.u8", "u1", "r", shape=(h, w))[s])
    F = np.where(k, np.where(g == 3, 90, 170), 0).astype("u1"); hole = nd.binary_fill_holes(k) & ~k; l, m = nd.label(hole); fin = np.isfinite(x[..., 0]) & (g > 0); x = np.where(np.isfinite(x), x, 0); far = np.zeros_like(k)
    for ax in (0, 1): p, t, d = steps(x, ax); e = (hole[p] | hole[t]) & (k | hole)[p] & (k | hole)[t] & (d > 1.75 * Q); far[p] |= e; far[t] |= e   # a bridge that steps too far closes nothing
    if m: big = np.r_[False, nd.maximum(nd.distance_transform_edt(np.pad(hole, 1))[1:-1, 1:-1], l, np.arange(1, m + 1)) > 8]; big |= np.bincount(l[hole & (~fin | far)], minlength=m + 1) > 0; F[hole] = np.where(big[l[hole]], 40, 210)   # over .5 mm to its rim: left open
    good = lambda F: (F == 90) | (F == 170) | (F == 210); V = np.where(good(F)[..., None], np.rint((x * 2 - .5) * 8) / 8, -1).astype("f4"); F, V, ct = F[:, ::-1], V[:, ::-1], ct[:, ::-1]; ok = good(F); c = ok.sum(1); f = np.flatnonzero(c); y = (V[..., 0] * ok).sum(1)[f] / c[f]
    if np.polyfit(f, y, 1)[0] < 0: F, V, ct = F[::-1, ::-1], V[::-1, ::-1], ct[::-1, ::-1]   # half a turn in its plane: z down, and never a mirror image
    ok = good(F); rr, cc = np.flatnonzero(ok.any(1)), np.flatnonzero(ok.any(0)); s = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1)); F, V, ct, ok = [np.ascontiguousarray(v[s]) for v in (F, V, ct, ok)]; nm = f"s{n:03d}"; d = f"{OUT}/{nm}"; os.makedirs(d)
    for j, c in enumerate("zyx"): Image.fromarray(np.ascontiguousarray(V[..., j])).save(f"{d}/{c}.tif", compression="tiff_adobe_deflate")
    Image.fromarray(F).save(d + "/filled.png", optimize=True); Image.fromarray(np.where(ok, ct, 0).astype("u1")).save(d + "/ct.jpg", quality=88); q = [float((F == v).sum()) * mm * mm / 100 for v in (90, 170, 210, 40)]; P = V[ok][:, ::-1]; bb = [P.min(0).tolist(), P.max(0).tolist()]
    json.dump({"format": "tifxyz", "type": "seg", "uuid": f"{a.name}-{nm}", "scale": [1 / (2 * Q)] * 2, "bbox": bb, "area_cm2": round(sum(q[:3]), 2), "volume": a.volume, "level": 0, "voxel_um": a.um}, open(d + "/meta.json", "w")); return [nm, "-", str(F.shape[0]), str(F.shape[1]), "%.2f" % sum(q[:3]), *["%.2f" % v for v in q], *["%.0f" % v for v in bb[0] + bb[1]]]
if __name__ == "__main__" and sys.argv[1] == "versus": versus(sys.argv[2], sys.argv[3])
elif __name__ == "__main__":
    p = argparse.ArgumentParser(); [p.add_argument(c) for c in ("o", "umb", "out", "name", "volume")]; p.add_argument("--min", type=float, default=1); p.add_argument("--um", type=float, default=7.91); p.add_argument("--procs", type=int, default=12); a = p.parse_args()
    O, OUT = a.o, a.out; mm = float(open(O + ".txt").read().split()[4]) * 2e-3 * a.um; h, w, Q, L, B, keep = cutup(O, a.umb, a.min, mm); os.makedirs(OUT)
    with get_context("fork").Pool(a.procs) as p: R = p.map(one, [(n, i, B[i - 1]) for n, i in enumerate(keep)], 1)
    open(OUT + "/sheets.tsv", "w").write("\t".join("sheet layer rows cols area_cm2 trusted likely small_hole_closed hole_left_open x_min y_min z_min x_max y_max z_max".split()) + "\n" + "\n".join("\t".join(r) for r in R) + "\n"); C = np.zeros((256, 3), "u1"); C[90] = 205; C[170] = 90, 150, 255; C[210] = 255, 170, 60; C[40] = 200, 40, 40; f = 12; T = []
    for r in R[:240]: m = np.asarray(Image.open(f"{OUT}/{r[0]}/filled.png")); T.append((r, Image.fromarray(C[m]).resize((max(m.shape[1] // f, 1), max(m.shape[0] // f, 1)), Image.BOX)))
    x = y = hh = 0; at = []
    for r, i in T:
        if x + i.width + 8 > 1800: x, y, hh = 0, y + hh, 0
        at.append((x, y)); x += max(i.width, 52) + 8; hh = max(hh, i.height + 18)
    I = Image.new("RGB", (1800, y + hh), (24, 24, 24)); D = ImageDraw.Draw(I)
    for (r, i), (x, y) in zip(T, at): I.paste(i, (x + 4, y + 14)); D.text((x + 4, y + 1), f"{r[0]} {float(r[4]):.1f}", fill=(230, 230, 230))
    I.save(OUT + "/overview-filled.png"); s = np.array([[float(v) for v in r[4:9]] for r in R]); t = np.sort(s[:, 0])[::-1]; print(f"{len(R)} sheets, {s[:, 0].sum():.1f} cm2: trusted {s[:, 1].sum():.1f}, likely {s[:, 2].sum():.1f}, small holes closed {s[:, 3].sum():.1f}; holes left open {s[:, 4].sum():.1f}; half of it in sheets of {t[np.searchsorted(np.cumsum(t), t.sum() / 2)]:.1f} cm2 and over")
