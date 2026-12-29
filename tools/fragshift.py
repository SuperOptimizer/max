"""fragshift.py FRAGDIR OUT.png [--um 9.36] [--from 3.24] [--ct ..]: does the ink people saw on the photograph lie on the ink the scan shows? The scan's own signal at the face (tools/fraglab.py's face.npz;
band -2 to 0), slow changes removed, ink less blank in its standard deviations, with the painted ink moved over +-1 mm: aligned labels peak at no shift. All, and by quarters of the map. Then the depth: the same
contrast in every depth, t = -8 to 6. Picture: photograph, scan at the face, scan with the paint's edge."""
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fraglab import tiles
Image.MAX_IMAGE_PIXELS = None; a = sys.argv[1:]; g = lambda k, v: a[a.index(k) + 1] if k in a else v; d = a[0]; ct = g("--ct", d + "/ct.zarr"); f = float(g("--um", 9.36)) / float(g("--from", 3.24)); j = ct + "/.zarray"; shape = json.load(open(j if os.path.exists(j) else ct + "/zarr.json"))["shape"]
s = np.load(d + "/surf.npz"); S = int(s["step"]) if "step" in s else 3; PX = S * (float(s["um"]) if "um" in s else 3.24) / 1000; t = np.load(d + "/face.npz")["t"]; n = s["n"] * (-1 if "--flip" in a else 1); k = np.isfinite(t); i = (s["ink"] > .5) & k; p = np.where(k[..., None], (s["p"] + .5) / f - .5 + n * np.nan_to_num(t)[..., None], 0)
T = np.arange(-8, 7); P = tiles(ct, shape, p, n, k, T, np.uint8); gs = ndi.gaussian_filter; av = lambda v, m, sg: gs(np.where(m, v, 0).astype(np.float32), sg) / np.maximum(gs(m.astype(np.float32), sg), 1e-3)
def flat(v): m = k & ~ndi.binary_dilation(i, iterations=3); z = np.where(k, v - av(v, m, 40), 0); q = np.clip(z, *np.percentile(z[k], [2, 98])); return np.where(k, av(q, k, 1), 0)
F = flat(P[(T >= -2) & (T <= 0)].mean(0, dtype=np.float32)); far = k & (ndi.distance_transform_edt(~i) > 6); sd = F[k].std(); R = int(1 / PX); st = 5
IY, FY = np.argwhere(i)[::7], np.argwhere(far)[::23]   # a seventh of the ink's cells, moved
def con(m, F_, dy, dx):
    def mean(q): y, x = q[:, 0] + dy, q[:, 1] + dx; g_ = (y >= 0) & (x >= 0) & (y < m.shape[0]) & (x < m.shape[1]); y, x = y[g_], x[g_]; g_ = m[y, x]; return F_[y[g_], x[g_]].mean() if g_.sum() > 400 else np.nan
    return (mean(IY) - mean(FY)) / F_[m].std()
h, w = k.shape; yy, xx = np.nonzero(i); cy, cx = int(np.median(yy)), int(np.median(xx))
for nm, sl in (("all", np.s_[:, :]), ("top left", np.s_[:cy, :cx]), ("top right", np.s_[:cy, cx:]), ("bottom left", np.s_[cy:, :cx]), ("bottom right", np.s_[cy:, cx:])):
    m = np.zeros_like(k); m[sl] = k[sl]; sh = np.arange(-(R // st) * st, R + 1, st); C = np.array([[con(m, F, y, x) for x in sh] for y in sh]); b = np.unravel_index(np.nanargmax(np.abs(C)), C.shape); o = np.hypot(*np.meshgrid(sh, sh)) * PX > .5
    print(d, nm, "contrast unmoved %+.3f sd; best %+.3f at %d, %d um; moved .5 mm or more: %.3f +- %.3f" % (con(m, F, 0, 0), C[b], round(sh[b[0]] * PX * 1000), round(sh[b[1]] * PX * 1000), np.nanmean(C[o]), np.nanstd(C[o])), flush=True)
print(" contrast by depth", {int(v): round(float(con(k, flat(q.astype(np.float32)), 0, 0)), 2) for v, q in zip(T, P) if v % 2 == 0 or abs(v) < 4})
ir = np.asarray(Image.open(d + "/ir.png").convert("L"), np.float32)[:h * S, :w * S].reshape(h, S, w, S).mean((1, 3)); D = ndi.uniform_filter(i.astype(np.float32), 700, mode="constant"); y, x = np.unravel_index(D.argmax(), D.shape); y, x = max(min(y, h - 350) - 350, 0), max(min(x, w - 350) - 350, 0); q = np.s_[y:y + 700, x:x + 700]
L = lambda v, m: (np.clip((v - np.percentile(v[m], 1)) / np.ptp(np.percentile(v[m], [1, 99])), 0, 1) * 255).astype(np.uint8); I3 = lambda v: np.stack([v] * 3, -1); A, B = L(ir, k)[q], L(F, k)[q]; E = I3(B).copy(); E[(i ^ ndi.binary_erosion(i))[q]] = (255, 0, 0); Image.fromarray(np.concatenate([I3(A), I3(B), E], 1)).save(a[1])
