"""stripseg.py CT.zarr/LEVEL OUTZONE CANVAS ... [--set complete|partial]: a strip's canvases (tools/strips.py) given HercuLabels' geometry (tools/hlabels.py), so labels3d.py takes them. OUTZONE/NAME. The written side is
the inner one (written_side in record.json, if there): on these meshes against n = d_row x d_col (printed: the share of normals towards the centre of curvature, 0 where that holds; a small flat place can mislead it). A cell is a mesh node (4 pixels). The CT along the outward normal (stripface.py's profile, smoothed over 1.5 cells):
the written face is the greatest fall from papyrus to air over 3 voxels between 4 voxels inside the mesh and 6 outside, 15 grey levels or more, and steady: within 1.5 voxels of the median of the 5 x 5 cells.
The back face: the first fall under the middle between papyrus and air going in, the gap: the air outside the face until papyrus. partial: ink only, vouched where painted, the geometry taken from the complete zone (OUTZONE without its last _partial) where that has the canvas. Prints what share of ink and blank
found a face, and the check: the faces against HercuLabels' at its 3D rows within 3 voxels, where the scroll has any."""
import glob, json, os, shutil, sys
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stripface import load, normals, profile, T
def inward(a, n, ok):
    p, m = a[ok][::7], n[ok][::7]; v = m[:, 1:] / np.maximum(np.linalg.norm(m[:, 1:], axis=1, keepdims=True), 1e-9); A = np.eye(2)[None] - v[:, :, None] * v[:, None]; c = np.linalg.solve(A.sum(0) + 1e-6 * np.eye(2), (A @ p[:, 1:, None]).sum(0))[:, 0]; return float((((c - p[:, 1:]) * v).sum(1) > 0).mean())
def geometry(ct, a, ok, side, fall=15):
    n = normals(a); pr = profile(ct, a, n, ok); pr = pr[::side]   # pr[k]: T[k] outward from the written side
    k = ok.astype(np.float32); w = np.maximum(ndi.gaussian_filter(k, 1.5), .05); s = np.stack([ndi.gaussian_filter(p * k, 1.5) / w for p in pr]); d = np.full(s.shape, -1e3, np.float32); d[2:-2] = (s[1:-3] + s[:-4]) / 2 - (s[3:-1] + s[4:]) / 2
    out = (T < -4) | (T > 6); d[out] = -1e3; b = np.clip(d.argmax(0), 1, len(T) - 2); i, j = np.indices(ok.shape); l, m, r = d[b - 1, i, j], d[b, i, j], d[b + 1, i, j]; f = T[b] + np.where((l > -999) & (r > -999) & (2 * m - l - r > 1e-3), np.clip(.5 * (r - l) / np.maximum(2 * m - l - r, 1e-3), -.5, .5), 0)
    good = ok & (m > fall); f = np.where(good, f, np.nan)
    def med(x):   # (ndi.generic_filter(x, np.nanmedian, 5) to the bit: a call of Python for every node was half a sheet's time)
        H, W = x.shape; q = np.pad(x.astype(np.float64), 2, constant_values=np.nan); o = np.empty_like(x)
        for a in range(0, H, 64):
            v = np.sort(np.lib.stride_tricks.sliding_window_view(q[a:a + 68], (5, 5)).reshape(-1, W, 25), -1); k = np.isfinite(v).sum(-1); g = lambda i: np.take_along_axis(v, i[..., None], -1)[..., 0]; o[a:a + 64] = (g(np.maximum(k - 1, 0) // 2) + g(np.minimum(k // 2, 24))) / 2
        return o
    with np.errstate(all="ignore"): steady = good & (np.abs(f - med(f)) < 1.5) & (ndi.uniform_filter(good.astype(float), 5) > .5)
    K = np.clip(np.rint(np.nan_to_num(f)).astype(int) + 24, 0, 48); back, gap = np.zeros(ok.shape), np.full(ok.shape, 13.); io, jo = i, j; pap = s[np.clip(K - 2, 0, 48), io, jo]; air = s[np.clip(K + 2, 0, 48), io, jo]; mid = (pap + air) / 2; alive = np.ones(ok.shape, bool)
    for t in range(2, 14): alive &= s[np.clip(K - t, 0, 48), io, jo] > mid; back[alive] = t
    g = np.zeros(ok.shape); alive[:] = True
    for t in range(1, 14): alive &= s[np.clip(K + t, 0, 48), io, jo] <= mid; g[alive] = t
    return n, f, f - back, g, steady
def follow(st, r):
    """the steady places that a disc of radius r cells covers, all of it steady (holes of one or two cells closed first): where a gap runs on along the face"""
    if r < 1: return st
    c = ndi.binary_closing(np.pad(st, 2), np.ones((3, 3), bool))[2:-2, 2:-2]; e = ndi.distance_transform_edt(np.pad(c, 1))[1:-1, 1:-1] > r; return st & (ndi.distance_transform_edt(~e) <= r if e.any() else e)
def main():
    a_ = sys.argv[1:]; part = "partial" in a_[a_.index("--set") + 1:] if "--set" in a_ else False; a_ = a_[:a_.index("--set")] if "--set" in a_ else a_; ct, O, *D = a_; A = np.zeros(4); allp = []
    for d in D:
        a, ok, m = load(d); r = json.load(open(d + "/record.json", encoding="utf8")); ink = np.array(Image.open(d + "/partial.png")) > 0 if part else m["ink"]; v = ink if part else m["vouched"] | ink
        if not v.any(): continue
        i = inward(a, normals(a), ok); side = r.get("written_side", -1); z = f"{O.removesuffix('_partial')}/{os.path.basename(d)}/geometry/"; o = f"{O}/{os.path.basename(d)}"; os.makedirs(o + "/geometry", exist_ok=True); os.makedirs(o + "/surface", exist_ok=True)
        if part and os.path.exists(z + "annotated_sheet.png") and z != o + "/geometry/": R = lambda k: tifffile.imread(z + k + ".tif"); n, f, back, gap, st = normals(a), side * R("written_face"), side * R("back_face"), R("written_gap"), np.array(Image.open(z + "steady.png")) > 0
        else: n, f, back, gap, st = geometry(ct, a, ok, side)
        for e in "zyx": shutil.copyfile(f"{d}/surface/{e}.tif", f"{o}/surface/{e}.tif")
        json.dump(r, open(o + "/record.json", "w")); json.dump(dict(written_side=side), open(o + "/geometry/lattice.json", "w")); Image.fromarray(ink.astype(np.uint8) * 255).save(o + "/ink.png"); Image.fromarray(v.astype(np.uint8) * 255).save(o + "/vouched.png")
        for k, x in (("face_offset", side * f), ("written_face", side * f), ("back_face", side * back), ("written_gap", gap)): tifffile.imwrite(f"{o}/geometry/{k}.tif", x.astype(np.float32), compression="zlib")
        for k, x in (("face_basis", np.where(st, 1, 0)), ("steady", st), ("annotated_sheet", ok)): Image.fromarray(np.uint8(x)).save(f"{o}/geometry/{k}.png")
        H, W = ok.shape; I = ink.reshape(H, 4, W, 4).mean((1, 3)) > .5; B = (v & ~ink).reshape(H, 4, W, 4).mean((1, 3)) > .5; A += (I.sum(), (I & st).sum(), B.sum(), (B & st).sum()); q = st & (I | B); allp.append((a + n * (side * np.nan_to_num(f))[..., None])[q]); w = f[q]
        print(os.path.basename(d), "normals inward %.2f" % i, "face at ink %.2f blank %.2f" % ((I & st).sum() / max(I.sum(), 1), (B & st).sum() / max(B.sum(), 1)), "outward of the mesh %s, thick %.1f, gap %.1f" % (np.percentile(w, (10, 50, 90)).round(1) if len(w) else "-", np.median((f - back)[q]) if len(w) else 0, np.median(gap[q]) if len(w) else 0), flush=True)
    print("all: face found at ink %.2f, blank %.2f" % (A[1] / max(A[0], 1), A[3] / max(A[2], 1)))
if __name__ == "__main__": main()
