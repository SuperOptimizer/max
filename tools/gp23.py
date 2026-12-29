"""gp23.py SEG.obj SEG_mask.png LABEL.png|tiff NAME OUTDIR [BLANKMM (1.0)]: the 2023 Grand Prize winners' letters (villa deprecated/ink-detection/all_labels) on the 2.4 um scan of Paris 4: canvases for tools/stripseg.py.
Only the letters and the mesh are used, no voxel of the 7.91 um scan they were drawn on. The mesh goes to 20260411134726 by the published matrix (dl/s3/metadata.json.gz, inverted), which is how the team's own
meshes of these segments got there (distance to them: median 8 voxels of 2.4 um, a node's spacing being 20).
The canvas: 9.6 um a pixel, a node every 4 pixels, cut in tiles of 2048 pixels; tiles without ink are left out. ink: the label over a half. vouched: ink, and papyrus .3 mm to BLANKMM from ink: the winners trained on windows
of 2 mm which held some ink and called all unpainted in them blank; farther off nothing is said. record.json has written_side, one for the whole segment: the side towards the scroll's middle."""
import gzip, json, os, sys
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
Image.MAX_IMAGE_PIXELS = None
OBJ, MASK, LAB, NAME, OUT = sys.argv[1:6]; BMM = float(sys.argv[6]) if len(sys.argv) > 6 else 1.; VX = "20260411134726"
def readobj(p):
    """vertices, uv, faces as (vertex, uv) index triples"""
    b = open(p, "rb").read().split(b"\n"); g = lambda k: np.array([l.split()[1:4] for l in b if l.startswith(k)], float)
    v, t = g(b"v "), np.array([l.split()[1:3] for l in b if l.startswith(b"vt ")], float); f = np.array([[w.split(b"/")[:2] for w in l.split()[1:4]] for l in b if l.startswith(b"f ")], int) - 1; return v, t, f
def raster(q, x, F, shape):
    """x (a value a corner) at the whole-numbered points of a grid, linear in each triangle; q: corners' places in the grid [n, 3, 2]"""
    o = np.full((*shape, x.shape[-1]), np.nan, np.float32); lo = np.ceil(q.min(1) - 1e-6).astype(int); hi = np.floor(q.max(1) + 1e-6).astype(int); n = hi - lo + 1; d = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1])
    ok = (n > 0).all(1) & (np.abs(d) > 1e-9) & (n < 200).all(1)
    for i in range(int(n[ok, 0].max())):
        for j in range(int(n[ok, 1].max())):
            k = np.nonzero(ok & (n[:, 0] > i) & (n[:, 1] > j))[0]
            if not len(k): continue
            p = lo[k] + (i, j); a, b, c = q[k, 0], q[k, 1], q[k, 2]; u = ((p[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1])) / d[k]; w = ((b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (p[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / d[k]
            s = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (p >= 0).all(1) & (p < shape).all(1); k, p, u, w = k[s], p[s], u[s, None], w[s, None]; o[p[:, 0], p[:, 1]] = x[k, 0] * (1 - u - w) + x[k, 1] * u + x[k, 2] * w
    return o
def main():
    J = json.load(gzip.open("dl/s3/metadata.json.gz"))["samples"]["PHercParis4"]["volumes"][VX]["properties"]["transforms"]; M = np.vstack([np.array(next(t for t in J if t["to_volume_id"] == "20230205180739")["transformation_matrix"]), [0, 0, 0, 1]]); I = np.linalg.inv(M)
    m = np.array(Image.open(MASK).convert("L")) > 0; H, W = m.shape; L = np.array(Image.open(LAB).convert("L")) > 127; assert L.shape[0] >= H and L.shape[1] >= W and L.shape[0] - H <= 256 and L.shape[1] - W <= 256, (L.shape, m.shape)
    out = int(L.sum()) - int(L[:H, :W].sum()); L = L[:H, :W]; v, t, f = readobj(OBJ); x = (v @ I[:3, :3].T + I[:3, 3])[:, ::-1]; x = (x + .5) / 4 - .5   # zyx, 9.6 um level
    r = 7.91 / 9.6; h, w = int(H * r) // 4, int(W * r) // 4; best = None
    for flip in (1, 0):   # v from below, as obj files have it, or from above
        uv = np.stack([(1 - t[:, 1] if flip else t[:, 1]) * H, t[:, 0] * W], -1); q = (uv * r - .5) / 4; a = raster(q[f[..., 1]], x[f[..., 0]], f, (h, w)); ok = np.isfinite(a[..., 0]); g = m[np.minimum(((np.arange(h) * 4 + .5) / r).astype(int), H - 1)][:, np.minimum(((np.arange(w) * 4 + .5) / r).astype(int), W - 1)]; iou = (ok & g).sum() / (ok | g).sum()
        if best is None or iou > best[0]: best = iou, a, ok, flip
    iou, a, ok, flip = best; ph, pw = h * 4, w * 4; ink = np.array(Image.fromarray(np.uint8(L) * 255).resize((round(W * r), round(H * r)), Image.BOX))[:ph, :pw] > 127
    n = np.cross(np.gradient(a, axis=0), np.gradient(a, axis=1)); k = np.isfinite(n).all(-1); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); st = np.linalg.norm(np.diff(a, axis=1), axis=-1); p, d = a[k][::11].astype(float), n[k][::11].astype(float)
    S = np.zeros(2)   # the middle of the scroll a z of 256: where the normals nearest that z meet
    for z in np.unique(p[:, 0] // 256): s = p[:, 0] // 256 == z; e = d[s, 1:] / np.maximum(np.linalg.norm(d[s, 1:], axis=1, keepdims=True), 1e-9); A = np.eye(2)[None] - e[:, :, None] * e[:, None]; c = np.linalg.solve(A.sum(0) + 1e-6 * np.eye(2), (A @ p[s, 1:, None]).sum(0))[:, 0]; S += (int((((c - p[s, 1:]) * e).sum(1) > 0).sum()), s.sum())
    side = 1 if S[0] / S[1] > .5 else -1; far = ndi.distance_transform_edt(~ink) * .0096; vou = ink | ((far > .3) & (far < BMM) & np.repeat(np.repeat(ok, 4, 0), 4, 1)); T = 0
    for i in range(0, h, 512):
        for j in range(0, w, 512):
            s = np.s_[i * 4:(i + 512) * 4, j * 4:(j + 512) * 4]; g = np.s_[i:i + 512, j:j + 512]
            if not (ink[s].any() and ok[g].any()): continue
            o = f"{OUT}/{NAME}-{i * 4:05d}-{j * 4:05d}"; os.makedirs(o + "/surface", exist_ok=True); T += 1
            for e, c in enumerate("zyx"): tifffile.imwrite(f"{o}/surface/{c}.tif", np.where(ok[g], a[g][..., e], -1).astype(np.float32), compression="zlib")
            Image.fromarray(np.uint8(ink[s]) * 255).save(o + "/ink.png"); Image.fromarray(np.uint8(vou[s]) * 255).save(o + "/vouched.png")
            json.dump(dict(scroll="PHercParis4", canvas=os.path.basename(o), canvas_shape=ink[s].shape, surface_scale=.25, voxel_um=9.6, pixel_um=9.6, written_side=side, at=[i * 4, j * 4]), open(o + "/record.json", "w"))
    A = 9.216e-7; print(NAME, "canvas", (H, W), "mesh against mask %.3f (v %s)" % (iou, "from below" if flip else "from above"), "label outside %d px" % out, "step %.2f voxels" % np.nanmedian(st), "normals inward %.2f -> side %d" % (S[0] / S[1], side), "ink %.2f cm2, on mesh %.2f; blank %.2f; tiles %d" % (ink.sum() * A, (ink & np.repeat(np.repeat(ok, 4, 0), 4, 1)).sum() * A, (vou & ~ink).sum() * A, T), "z %d..%d" % (np.nanmin(a[..., 0]), np.nanmax(a[..., 0])), flush=True)
main()
