"""ownseg.py: a canvas in HercuLabels' form (tools/hlabels.py) for a segment of which HercuLabels has only 3D rows: PHerc0814's 46527 with the organisers' masks (label set 20260918, S3) on their
mesh in the 9.362 um scan. The faces: the papyrus' edge on the written side, measured
here on the CT along the normal (cells of 4 pixels, smoothed over 1.5 cells), within 3 voxels of what HercuLabels measured at its rows' points around; the back face and the gap are the nearest
point's. ownseg.py CT.zarr/LEVEL. Writes dl/own/9.36um/PHerc0814/organisers_46527/{train,validation}: the masks do not overlap (validation is taken out of the other)."""
import json, os, sys
import numpy as np, tifffile, pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
z = np.stack([tifffile.imread(f"dl/s46527/mesh/{c}.tif").astype(np.float32) for c in "zyx"], -1); m = np.load("dl/s46527/s3/masks.npz"); i, s, v = (m[k][::4, ::4] for k in "isv"); Q, G = [], {}
K = ("face_offset", "face_basis", "written_face", "back_face", "steady", "annotated_sheet", "written_gap")
for w in ("", "_validation"):
    f = f"dl/herculabels/3d/9.36um/PHerc0814/organisers_fine_pherc0814{w}/20260226000000-2.399um-20260918{w.replace('_', '-')}.parquet"; c = pq.read_table(f, columns=["points_zyx"])["points_zyx"].combine_chunks(); Q.append(c.values.values.to_numpy().reshape(-1, 3))
    g = pq.read_table(f.replace("/3d/", "/geometry/3d/").replace(".parquet", ".geometry.parquet"))
    for k in K + ("written_side",): G.setdefault(k, []).append(np.array(g[k].to_pylist(), np.float32))
Q = np.concatenate(Q); G = {k: np.concatenate(t) for k, t in G.items()}; assert (G["written_side"] == -1).all(); kn = (G["annotated_sheet"] == 1) & ((G["face_basis"] == 1) | (G["steady"] == 1))
z[~(np.isfinite(z).all(-1) & (z > 0).all(-1))] = -1; H, W = i.shape; a = np.where(z < 0, np.nan, z); y, x = np.mgrid[0:H:4, 0:W:4]; p = np.stack([ndi.map_coordinates(a[..., k], [np.minimum(y + 1.5, H - 1) / 5, np.minimum(x + 1.5, W - 1) / 5], order=1) for k in range(3)], -1); ok = np.isfinite(p).all(-1)
n = np.cross(np.gradient(a, axis=0), np.gradient(a, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
val = np.where(G["face_basis"] == 1, G["face_offset"], G["written_face"]); T = cKDTree(Q[kn]); vk = val[kn]
def prior(q, lo):
    """the rows' faces around q, within 40 voxels, weighed by distance (8), those nearer than lo left out"""
    d, j = T.query(q, k=64, distance_upper_bound=40); w = np.where(np.isfinite(d) & (d >= lo), np.exp(-.5 * (np.where(np.isfinite(d), d, 0) / 8) ** 2) + 1e-9, 0); j[~np.isfinite(d)] = 0
    with np.errstate(invalid="ignore"): return np.where(w.sum(1) > 1e-6, (w * vk[j]).sum(1) / w.sum(1), np.nan)
CT = sys.argv[1]; N = np.stack([ndi.map_coordinates(n[..., k], [np.minimum(y + 1.5, H - 1) / 5, np.minimum(x + 1.5, W - 1) / 5], order=1, mode="nearest") for k in range(3)], -1); ok &= np.isfinite(N).all(-1)
need = ndi.binary_dilation((s | v)[::4, ::4], iterations=6) & ok; o0 = np.floor(p[need].min(0)).astype(int) - 24; e0 = np.ceil(p[need].max(0)).astype(int) + 25; V = read(CT, *map(int, o0), *map(int, e0 - o0)); t = np.arange(-16, 17); prof = np.zeros((len(t), *ok.shape), np.float32)
for b, u in enumerate(t): prof[b][need] = ndi.map_coordinates(V, (p[need] + N[need] * u - o0).T, order=1, output=np.float32)
w0 = np.maximum(ndi.gaussian_filter(need.astype(np.float32), 1.5), 1e-3); prof = np.stack([ndi.gaussian_filter(q, 1.5) / w0 for q in prof])
def edge(pr, at):
    """the papyrus' edge towards the written side (against n) within 3 voxels of the prior: the greatest fall over 3 voxels; and its size"""
    q = prof[:, at[0], at[1]]; c = np.full(q.shape, -1e3); c[2:-2] = (q[3:-1] + q[4:]) / 2 - (q[1:-3] + q[:-4]) / 2; c[np.abs(t[:, None] - pr) > 3.01] = -1e3; b = c.argmax(0); b = np.clip(b, 1, len(t) - 2); k = np.arange(q.shape[1]); l, m_, r = c[b - 1, k], c[b, k], c[b + 1, k]
    f = np.where((l > -999) & (r > -999) & (2 * m_ - l - r > 1e-3), .5 * (r - l) / np.maximum(2 * m_ - l - r, 1e-3), 0); return t[b] + np.clip(f, -.5, .5), m_
at = np.nonzero(need); pr = prior(p[need], 0); fa, co = edge(np.nan_to_num(pr, nan=99), at); good = np.isfinite(pr) & (co > 15); face_ = np.full(ok.shape, np.nan); face_[at[0][good], at[1][good]] = fa[good]
# the check: at the rows' own points, the prior made without the rows nearer than 12 voxels, against what HercuLabels measured there
D = cKDTree(p[need]); dd, jj = D.query(Q[kn]); w = dd < 4; q = tuple(a_[jj[w]] for a_ in at); P2 = prior(Q[kn][w], 12); f2, c2 = edge(np.nan_to_num(P2, nan=99), q); g2 = np.isfinite(P2) & (c2 > 15); er = np.abs(f2 - vk[w])[g2]
print("own edge against HercuLabels' at %d of its points (prior from points 12 voxels off or more): found at %.2f, median difference %.2f voxels, within 1 %.2f, within 2 %.2f; the prior alone %.2f within 2" % (w.sum(), g2.mean(), np.median(er), (er <= 1).mean(), (er <= 2).mean(), (np.abs(P2 - vk[w])[np.isfinite(P2)] <= 2).mean()))
d, j = T.query(np.where(ok[..., None], p, -1e6), distance_upper_bound=40); hit = np.isfinite(face_) & np.isfinite(d); j[~np.isfinite(d)] = 0; j = np.nonzero(kn)[0][j]
u = (s | v)[::4, ::4]; print("cells with a face: ink %.2f, blank %.2f" % (hit[u & i[::4, ::4]].mean(), hit[u & ~i[::4, ::4]].mean()))
for name, k in (("train", s & ~v), ("validation", v)):
    o = "dl/own/9.36um/PHerc0814/organisers_46527/" + name; os.makedirs(o + "/surface", exist_ok=True); os.makedirs(o + "/geometry", exist_ok=True)
    for q, e in enumerate("zyx"): tifffile.imwrite(f"{o}/surface/{e}.tif", z[..., q])
    json.dump(dict(scroll="PHerc0814", voxel_um=9.362, pixel_um=2.4027 * 4, surface_scale=.2), open(o + "/record.json", "w")); json.dump(dict(written_side=-1), open(o + "/geometry/lattice.json", "w"))
    Image.fromarray(((i & k) * 255).astype(np.uint8)).save(o + "/ink.png"); Image.fromarray((k * 255).astype(np.uint8)).save(o + "/vouched.png")
    for e in K:
        r = np.where(hit, face_ if e in ("face_offset", "written_face") else 1 if e in ("face_basis", "steady", "annotated_sheet") else G[e][j], np.nan if e in ("face_offset", "written_face", "back_face", "written_gap") else 0)
        if e in ("face_basis", "steady", "annotated_sheet"): Image.fromarray(r.astype(np.uint8)).save(f"{o}/geometry/{e}.png")
        else: tifffile.imwrite(f"{o}/geometry/{e}.tif", r.astype(np.float32))
