"""revrender.py SET ...: the pictures of the label review (review/index.html is tools/revpage.py's). For each canvas of a set and each labelled region on it: the scan flattened along the written face (mean of the
two voxels under it; where no face was found, the depth of the nearest place that has one), the paint's outline (red), the edge of what was called blank (blue), what is marked but the training set leaves
unknown (yellow), the paint alone, and beside it the team's ink map or the photograph; per canvas cuts through the scan with the set's own voxels. Writes review/img/SET/* and review/meta/SET.json. A canvas already in the json is skipped."""
import json, os, re, sys, glob
import numpy as np, pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d
from fraglab import tiles
from zr import read
Image.MAX_IMAGE_PIXELS = None
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/"); ST = 3; HL = R + "/dl/herculabels/3d/"; C = R + "/dl/ct/"; OWN = R + "/dl/own/9.36um/PHerc0814/organisers_46527/"
V139, V841, V9, V814, V1667 = "20250728140407-9.362um-1.2m-113keV-masked.zarr/0", "20250821151531-9.366um-1.2m-113keV-masked.zarr/0", "20250521125136-8.640um-1.2m-116keV-masked.zarr/0", "20250804134230-9.362um-1.2m-113keV-masked.zarr/0", "20251217075048-2.399um-0.2m-78keV-masked.zarr/2"
# name: scan, label set, zones or canvas folders, map, face carried on, canvases left out
S = {"0841-studio": (V841, "pherc0841-studio", ["studio_pherc0841"], HL + "9.36um/PHerc0841/team*/*.parquet", 0, ()), "0814-studio": (V814, "pherc0814-studio-x46527", ["studio_pherc0814"], HL + "9.36um/PHerc0814/team*/*.parquet", 0, ()),
     "0814-46527": (V814, "pherc0814-46527", [OWN + "train", OWN + "validation"], HL + "9.36um/PHerc0814/team*/*.parquet", 0, ()), "0009b-studio": (V9, "pherc0009b-studio", ["studio_pherc0009b"], HL + "8.64um/PHerc0009B/team*/*.parquet", 0, ()),
     "1667-org": (V1667, "pherc1667-org", ["organisers_2um_pherc1667"], R + "/dl/map1667/*.parquet", 0, ("20251212185248",)), "0139-org9": (V139, "pherc0139-org9", ["organisers_pherc0139"], HL + "9.36um/PHerc0139/team*/*.parquet", 0, ()),
     "p4-org": ("../p4thin/2", "pherc-p4-org", ["organisers_2um_phercparis4"], "p4", 0, ("20231016151002",)), "0358-tschudi": ("20250821151737-9.362um-1.2m-113keV-masked.zarr/0", "pherc0358-tschudi-e", ["tschudi_pherc0358_h87", "tschudi_pherc0358_h91"], "", 1, ()),
     "0846a-prize": ("20250728152254-9.362um-1.2m-113keV-masked.zarr/0", "pherc0846a-prize-e", ["pherc0846a_chen_prize_sheet"], "", 1, ()), "0846b-chen": ("20250804142305-9.362um-1.2m-113keV-masked.zarr/0", "pherc0846b-chen-e", ["chen_pherc0846b_hand"], "", 1, ())}
F = {"0500p2-ir": (R + "/dl/ir500b", C + "20250820143440-9.362um-1.2m-113keV-masked.zarr/0", "pherc0500p2-ir", -1, 1.0), "frag3-ir": (R + "/dl/frag/frag3", "", "frag3-ir", 1, 9.36 / 3.24), "frag1-ir": (R + "/dl/frag/frag1", "", "frag1-ir", 1, 9.36 / 3.24), "frag4-ir": (R + "/dl/frag/frag4", "", "frag4-ir", 1, 9.36 / 3.24), "frag2-ir": (R + "/dl/frag/frag2", "", "frag2-ir", 1, 9.36 / 3.24)}
P4B = [(7168, 3072, 4096), (9216, 3072, 4096), (10240, 3072, 4096), (11264, 3072, 4096), (12288, 4096, 4096), (13312, 3072, 4096), (15360, 3072, 4096)]
def shp(p): j = p + "/zarr.json"; return json.load(open(j if os.path.exists(j) else p + "/.zarray"))["shape"]
def points(fs):
    P, L = [], []
    for f in fs:
        t = pq.read_table(f, columns=["label", "points_zyx"]); l = np.array(t["label"].to_pylist()) == "ink"; c = t["points_zyx"].combine_chunks(); o = c.offsets.to_numpy(); P.append(c.values.values.to_numpy().reshape(-1, 3)[o[0]:o[-1]].astype(np.float32)); L.append(np.repeat(l, np.diff(o)))
    return np.concatenate(P), np.concatenate(L)
def edge(m): return m & ~ndi.binary_erosion(m)
def bar(im, mm):
    """a strip under the picture with a bar of 5 mm (1 mm on small ones)"""
    w, h = im.size; o = Image.new("L", (w, h + 22), 0); o.paste(im, (0, 0)); d = ImageDraw.Draw(o); n = 5 if 5 / mm < w * .6 else 1; d.rectangle((8, h + 12, 8 + round(n / mm), h + 16), fill=255); d.text((14 + round(n / mm), h + 6), f"{n} mm", fill=255); return o
def pal(H, W, L):
    """an indexed picture, see-through but for the masks"""
    a = np.zeros((H + 22, W), np.uint8); cols = [0, 0, 0]
    for e, (m, c) in enumerate(L): a[:H][m] = e + 1; cols += list(c)
    o = Image.fromarray(a, "P"); o.putpalette(cols); return o
def cuts(ct, la, q, name, out, shape):
    """through one place: across the scroll's axis and along it, plain and with the voxels the trainer sees"""
    W = []; n = 128; c = np.rint(q).astype(int)
    for d in ((1, n, n), (n, 1, n)):
        o = np.clip(c - np.array(d) // 2, 0, np.array(shape) - d); b = read(ct, *map(int, o), *d).squeeze(); l = read(la, *map(int, o), *d).squeeze(); g = np.stack([b] * 3, -1).astype(np.float32); m = g.copy()
        for k, col in ((l > 127, (255, 40, 40)), (l == 1, (60, 120, 255)), (l == 2, (60, 200, 160))): m[k] = m[k] * .55 + np.array(col) * .45
        W += [np.kron(t.clip(0, 255).astype(np.uint8), np.ones((3, 3, 1), np.uint8)) for t in (g, m)]
    Image.fromarray(np.concatenate(W, 1)).save(out, quality=80); return [int(v) for v in c]
def emit(sn, name, k, P, ink, vou, tau_i, tau_b, un, mm, side, M=None, photo=None):
    """one region's files"""
    b = f"{sn}/{re.sub('[^A-Za-z0-9_.-]', '_', name)}-{k}"; D = R + "/review/img/"; os.makedirs(D + sn, exist_ok=True); H, W = ink.shape; ok = P > 0; v = P[ok]
    if side > 0: P, ink, vou, un = (t[:, ::-1] for t in (P, ink, vou, un)); M = None if M is None else M[:, ::-1]; photo = None if photo is None else photo[:, ::-1]
    lo, hi = np.percentile(v, [1, 99]) if len(v) > 50 else (0, 255); g = np.where(P > 0, np.clip((P - lo) / max(hi - lo, 1) * 225 + 20, 0, 255), 0).astype(np.uint8)
    bar(Image.fromarray(g), mm).save(D + b + "-ct.jpg", quality=72)
    pal(H, W, [(edge(vou | ink), (70, 140, 255)), (edge(un) & ~edge(ink), (255, 210, 0)), (edge(ink) | edge(ndi.binary_dilation(ink)) & ~ink, (255, 45, 45))]).save(D + b + "-lab.png", transparency=0, optimize=True)
    pal(H, W, [(vou & ~ink, (232, 226, 208)), (ink, (20, 16, 12))]).save(D + b + "-ink.png", transparency=0, optimize=True)
    r = {"b": b, "w": W, "h": H + 22}
    if M is not None: bar(Image.fromarray(M.astype(np.uint8)), mm).save(D + b + "-map.jpg", quality=72); r["map"] = 1
    if photo is not None: bar(Image.fromarray(photo.astype(np.uint8)), mm).save(D + b + "-photo.jpg", quality=80); r["photo"] = 1
    return r
def regions(m, pad):
    """boxes of the marked parts, joined where less than 2 pads apart"""
    L, n = ndi.label(ndi.binary_dilation(m, iterations=pad)); B = [[s.start, t.start, s.stop, t.stop] for s, t in ndi.find_objects(L)]; go = True
    while go:
        go = False
        for i in range(len(B)):
            for j in range(i + 1, len(B)):
                a, b = B[i], B[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]: B[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]; del B[j]; go = True; break
            if go: break
    return B
def stats(ink, vou, L, mm):
    """what of the paint and the blank the set really holds, and where another canvas says otherwise"""
    far = ndi.distance_transform_edt(~ink) * mm; t = (L == 255) | (L == 1); un = (ink | vou) & (ndi.distance_transform_edt(~t) * mm > .25); A = (mm / 10) ** 2; bl = vou & ~ink & (far > .3); deep = ink & (ndi.distance_transform_edt(ink) * mm > .1)
    return un, dict(ink=ink.sum() * A, blank=(vou & ~ink).sum() * A, ink_out=(un & ink).sum() * A, blank_out=(un & ~ink).sum() * A, other_ink=(bl & (L == 255)).sum() * A, other_blank=(deep & (L == 1)).sum() * A)
def add(a, b):
    for k in b: a[k] = float(a.get(k, 0) + b[k])
def main():
    os.makedirs(R + "/review/meta", exist_ok=True)
    for a in sys.argv[1:]:
        sn, *only = a.split(":"); f = f"{R}/review/meta/{sn}.json"; J = json.load(open(f)) if os.path.exists(f) else {}; rng = np.random.default_rng(1)
        if sn in F:
            d, ct, la, fl, fr = F[sn]; ct = ct or d + "/ct.zarr"; la = f"{R}/set/{la}.zarr"; s = np.load(d + "/surf.npz"); st = int(s["step"]) if "step" in s else 3; t = np.load(d + "/face.npz")["t"]; mm0 = st * (float(s["um"]) if "um" in s else 3.24) / 1000; mk = s["mask"] > .5; ink = s["ink"] > .5
            p = (s["p"] + .5) / fr - .5; n = s["n"] * fl; ok = mk & np.isfinite(p).all(-1) & np.isfinite(n).all(-1); i = ndi.distance_transform_edt(~np.isfinite(t), return_distances=False, return_indices=True); q = p + n * t[tuple(i)][..., None]; z = 2; q, n, ok, ink, mk = (v[::z, ::z] for v in (q, n, ok, ink, mk)); q = np.where(ok[..., None], q, 0); n = np.where(ok[..., None], n, 0)
            ir = np.asarray(Image.open(d + "/ir.png").convert("L"), np.float32); h, w = t.shape; ir = ir[:h * st, :w * st].reshape(h, st, w, st).mean((1, 3))[:h // z * z, :w // z * z].reshape(h // z, z, w // z, z).mean((1, 3)); h, w = ir.shape; q, n, ok, ink, mk = (v[:h, :w] for v in (q, n, ok, ink, mk)); lo, hi = np.percentile(ir[mk], [.5, 99.5]); ir = np.clip((ir - lo) / (hi - lo) * 255, 0, 255)
            P = tiles(ct, shp(ct), q, n, ok, (-2, -1, 0)).mean(0); T = np.stack([(v > 127) * 255 + (v > .5) * (v < 1.5) for v in tiles(la, shp(ct), q, n, ok, (-1, 0))]).max(0).astype(np.uint8); mm = mm0 * z; un, sta = stats(ink & ok, mk & ok, T, mm); y0, x0 = [v.min() for v in np.nonzero(mk)]; y1, x1 = [v.max() + 1 for v in np.nonzero(mk)]; w = np.s_[y0:y1, x0:x1]
            r = emit(sn, sn, 0, P[w], ink[w], mk[w], 0, 0, un[w], mm, 0, photo=ir[w]); k = np.argwhere(T == 255); k = k[np.linspace(0, len(k) - 1, 6).astype(int)[1:-1]]; cu = []
            for e, (y, x) in enumerate(k): cu.append({"f": f"{sn}/cut-{e}.jpg", "at": cuts(ct, la, q[y, x], sn, f"{R}/review/img/{sn}/cut-{e}.jpg", shp(ct))})
            J[sn] = dict(sta, regions=[r], cuts=cu); json.dump(J, open(f, "w")); print(sn, sta, flush=True); continue
        ct, la, zs, mp, carry, left = S[sn]; ct = C + ct; la = f"{R}/set/{la}.zarr"; shape = shp(ct); PL = None
        for d in [d for z in zs for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
            nm = os.path.basename(d)
            if nm in J or any(l in nm for l in left) or (only and not any(o in nm for o in only)): continue
            c = hlabels.Canvas(d); mm = c.pxum * ST / 1000; H, W = c.ink.shape; side = c.side if c.side in (1, -1) else 1
            g = labels3d.face(c, False)
            if carry: import edge as ed; g = ed.fill(c, g * c.side, ct) * c.side
            some = np.isfinite(g).any(); g = g[tuple(ndi.distance_transform_edt(~np.isfinite(g), return_distances=False, return_indices=True))] if some else np.zeros_like(g)
            I, V = c.ink[::ST, ::ST], c.vou[::ST, ::ST]; N = c.normals(); sta, rs, cc = {}, [], []; pad = round(.8 / mm); B = regions(I | V, pad)
            M0 = None
            if mp and mp != "p4":
                if "1667" in sn: fs = glob.glob(f"{R}/dl/map1667/{nm.split('-')[0]}*.parquet"); PL = points(fs) if fs else None
                elif PL is None: PL = points(glob.glob(mp))
            for e, (y0, x0, y1, x1) in enumerate(sorted(B, key=lambda b: -I[b[0]:b[2], b[1]:b[3]].sum())):
                y1, x1 = min(y1, I.shape[0]), min(x1, I.shape[1]); w = np.s_[y0:y1, x0:x1]; y, x = np.mgrid[y0:y1, x0:x1] * ST; q = labels3d.up(c.a, y * c.s, x * c.s); n = labels3d.up(N, y * c.s, x * c.s) * side; gg = g[np.minimum(y // 4, g.shape[0] - 1), np.minimum(x // 4, g.shape[1] - 1)] * side
                q = q + n * gg[..., None]; ok = np.isfinite(q).all(-1) & np.isfinite(n).all(-1); q[~ok] = 0; n[~ok] = 0; ok &= ((q > 2) & (q < np.array(shape) - 3)).all(-1); P = tiles(ct, shape, q, n, ok, (-2, -1, 0)).mean(0)
                T = np.stack([(v > 127) * 255 + (v > .5) * (v < 1.5) for v in tiles(la, shape, q, n, ok, (-1, 0))]).max(0).astype(np.uint8); i, v = I[w], V[w]; un, z = stats(i, v, T, mm); add(sta, z); m = None
                if mp == "p4":
                    m = np.full(i.shape, 90.); r_ = R + "/dl/p4over/v3q/2"
                    for b in P4B:
                        k = ok & ((q >= b) & (q < np.array(b) + 1024)).all(-1)
                        if k.sum() > 200: m[k] = tiles(r_, shape, q, n, k, (-4, -3, -2, -1, 0, 1, 2)).max(0)[k]
                    m = m if (m != 90).mean() > .02 else None
                elif PL is not None and ok.any():
                    k = q[ok]; lo, hi = k.min(0) - 6, k.max(0) + 6; j = ((PL[0] / c.q > lo) & (PL[0] / c.q < hi)).all(-1); a, l = PL[0][j] / c.q, PL[1][j]
                    if len(a) > 50:
                        r, u = cKDTree(k).query(a, distance_upper_bound=7); f_ = np.isfinite(r); yy, xx = np.nonzero(ok); A, Z = np.zeros(i.shape), np.zeros(i.shape); np.add.at(A, (yy[u[f_]], xx[u[f_]]), l[f_]); np.add.at(Z, (yy[u[f_]], xx[u[f_]]), 1.)
                        A, Z = ndi.gaussian_filter(A, 2.5), ndi.gaussian_filter(Z, 2.5); m = np.where(Z > 2e-3, A / np.maximum(Z, 1e-9) * 235 + 10, 90) if f_.sum() > 50 else None
                rs.append(emit(sn, nm, e, P, i, v, 0, 0, un, mm, side, M=m)); k = np.argwhere(T == 255)
                if len(k): cc.append((q[tuple(k[rng.integers(len(k))])], len(k)))
            cu = []
            for e, (q, _) in enumerate(cc[:1 if len(S[sn][2]) == 1 and len(hlabels.canvases(zs)) > 12 else 3]): fn = f"{sn}/{re.sub('[^A-Za-z0-9_.-]', '_', nm)}-cut{e}.jpg"; cu.append({"f": fn, "at": cuts(ct, la, q, nm, f"{R}/review/img/{fn}", shape)})
            J[nm] = dict(sta, regions=rs, cuts=cu, side=int(c.side) if c.side in (1, -1) else 0); json.dump(J, open(f, "w")); print(sn, nm, "ink %.2f regions %d" % (sta.get("ink", 0), len(rs)), flush=True)
if __name__ == "__main__": main()
