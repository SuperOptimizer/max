"""openface.py SHEETS CT.zarr/LEVEL UM MAPS ORDERS.tsv FALL AIR [SHEET,...]: how far a clear gap follows the face: on soft3d.py's grid (4 pixels, .037 mm) the places with a steady face and a fall over FALL; holes of one or two cells closed; a place's length is the diameter of the largest disc of such places that covers it (stripseg.py's follow).
Against it the same for falls over FALL 5 to 10 voxels inside a sheet, under faces with open air (all under AIR 4 to 9 voxels before them): splits and texture. Prints cm2 left for each least length, per sheet, and what share of the open faces' area the inner falls cover."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage as ndi
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "teach")]
import stripseg
from stripface import normals, profile
from sheetrender import mesh, UMP
S, CT, UM, M, F, FALL, AIR = sys.argv[1:8]; UM, FALL, AIR = float(UM), float(FALL), float(AIR); OD = dict(l.split("\t")[:2] for l in open(F).read().split("\n")[1:] if l); LEN = (0, .5, .75, 1, 1.5, 2, 3, 4, 5); C = UMP * 4e-3
def lat(g, y, x): return ndi.map_coordinates(g, [y, x], order=1, mode="nearest")
def follow(st, mm): return stripseg.follow(st, mm / C / 2)
def one(k):
    side = -1 if OD[k] == "rev" else 1; z = np.load(f"{M}/{k}.npz"); q = np.all([z[n + ("r" if side < 0 else "")] > 0 for n in ("v3", "v4", "st") if n in z.files], 0); m = mesh(f"{S}/{k}").astype(np.float64); px = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0] * UM / UMP; h, w = q.shape[0] // 4, q.shape[1] // 4; q = q[1:h * 4:4, 1:w * 4:4]
    y, x = np.meshgrid((np.arange(h) * 4 + 1.5) / px, (np.arange(w) * 4 + 1.5) / px, indexing="ij"); ok = lat(np.isfinite(m[..., 0]).astype(np.float32), y, x) > .999; mm = np.nan_to_num(m); c = np.stack([lat(mm[..., i], y, x) for i in range(3)], -1); c[~ok] = np.nan
    pr0 = profile(CT, c, normals(c), ok); stripseg.profile = lambda *a: pr0   # read once
    st = stripseg.geometry(CT, c, ok, side, FALL)[4]; _, f15, _, _, s15 = stripseg.geometry(CT, c, ok, side)
    pr = pr0[::side]; v = ok.astype(np.float32); W = np.maximum(ndi.gaussian_filter(v, 1.5), .05); s = np.stack([ndi.gaussian_filter(p * v, 1.5) / W for p in pr]); d = np.full(s.shape, -1e3, np.float32); d[2:-2] = (s[1:-3] + s[:-4]) / 2 - (s[3:-1] + s[4:]) / 2
    i, j = np.nonzero(s15); K = np.rint(f15[i, j]).astype(int) + 24; op = np.zeros(ok.shape, bool); op[i, j] = s[np.clip(K[None] + np.arange(4, 10)[:, None], 0, 48), i, j].max(0) < AIR; B = d[np.clip(K[None] - np.arange(5, 11)[:, None], 2, 46), i, j]; g = np.full(ok.shape, -99.); g[i, j] = np.where(B.max(0) > FALL, 5 + B.argmax(0), -99)
    a = C * C / 100; return k, [float((follow(st, L) & q).sum() * a) for L in LEN], [float(follow(op & (g > 0), L).sum() * a) for L in LEN], float(op.sum() * a)
if __name__ == "__main__":
    N = sys.argv[8].split(",") if len(sys.argv) > 8 else [k for k in OD if OD[k] in ("fwd", "rev")]; T = np.zeros(len(LEN)); I = np.zeros(len(LEN)); A = 0; print("sheet: cm2 with a length of", *LEN, "mm or more | inner falls, cm2 | open area", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))) as e:
        for k, a, b, o in e.map(one, N): T += a; I += b; A += o; print(k, *("%.1f" % v for v in a), "|", *("%.2f" % v for v in b), "| %.1f" % o, flush=True)
    print("ALL", *("%.1f" % v for v in T), "| inner falls, share of the open area:", *("%.4f" % (v / A) for v in I), "| open %.1f" % A)
