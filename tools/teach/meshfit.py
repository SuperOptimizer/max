"""meshfit.py SHEETS CT.zarr/0 UM fwd|rev OUT.tsv [--labels V.zarr MAPS]: how far a public mesh lies from the papyrus face soft3d.py would write to. On soft3d's own grid of 4 pixels: any fall from papyrus to air (stripseg.geometry's measure, 15 grey levels) within 16 voxels of the mesh, the nearest one, on the written side; and soft3d's
own face (4 voxels in to 6 out, steady), outside which nothing is written. Per sheet: cm2 of mesh, share with soft3d's face, offset 10/50/90%, share whose nearest face is within 2, 4, 8 voxels, share with none in 16.
--labels: the nets' AUC against a person's ink and blank (within 8 voxels along the normal) by the distance of the nearest face from the mesh, and with and without soft3d's face."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
from scipy import ndimage as ndi
from scipy.stats import rankdata
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import stripseg
from stripface import normals, profile, T
from sheetrender import mesh, UMP
a = sys.argv[1:]; S, CT, UM, RD, O = a[0], a[1], float(a[2]), a[3], a[4]; SIDE = -1 if RD == "rev" else 1; LB = a[6:8] if "--labels" in a else None
def lat(g, y, x): return ndi.map_coordinates(g, [y, x], order=1, mode="nearest")
def one(k):
    m = mesh(f"{S}/{k}").astype(np.float64); px = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0] * UM / UMP; h, w = int(m.shape[0] * px) // 4, int(m.shape[1] * px) // 4
    y, x = np.meshgrid((np.arange(h) * 4 + 1.5) / px, (np.arange(w) * 4 + 1.5) / px, indexing="ij"); g = np.isfinite(m[..., 0]); mm = np.nan_to_num(m); ok = lat(g.astype(np.float32), y, x) > .999; c = np.stack([lat(mm[..., i], y, x) for i in range(3)], -1); c[~ok] = np.nan
    if not ok.any(): return k, None
    n, f, _, _, st = stripseg.geometry(CT, c, ok, SIDE); st = st & ok & np.isfinite(f)
    pr = profile(CT, c, normals(c), ok)[::SIDE]; q = ok.astype(np.float32); W = np.maximum(ndi.gaussian_filter(q, 1.5), .05); s = np.stack([ndi.gaussian_filter(p * q, 1.5) / W for p in pr]); d = np.full(s.shape, -1e3, np.float32); d[2:-2] = (s[1:-3] + s[:-4]) / 2 - (s[3:-1] + s[4:]) / 2
    top = (d > 15) & (d >= np.roll(d, 1, 0)) & (d >= np.roll(d, -1, 0)) & (np.abs(T) <= 16)[:, None, None]; far = np.where(top, np.abs(T)[:, None, None], 99).min(0)[ok]; F = f[st]; L = None
    if LB:
        N = np.nan_to_num(n); r = np.zeros(ok.shape, np.uint8); K = {}
        for t in range(-8, 9):
            q = np.rint(np.nan_to_num(c) + N * t).astype(int); b = q // 128
            for u in np.unique(b[ok], axis=0):
                p = f"{LB[0]}/%d.%d.%d" % tuple(u); u = tuple(u)
                if u not in K: K[u] = np.frombuffer(Zstd().decode(open(p, "rb").read()), np.uint8).reshape((128,) * 3) if os.path.exists(p) else None
                if K[u] is None: continue
                z = ok & (b == u).all(-1); v = K[u][tuple((q[z] - np.array(u) * 128).T)]; r[z] = np.maximum(r[z], np.where(v > 128, 2, np.where((v > 0) & (v != 2), 1, 0)))
        M = np.load(f"{LB[1]}/{k}.npz"); e = "" if RD == "fwd" else "r"; P = [M[j + e] for j in ("v3", "v4", "st")]; good = np.all([p > 0 for p in P], 0); P = ndi.uniform_filter(np.mean(P, 0, dtype=np.float32), 9); H, Q = min(h, P.shape[0] // 4), min(w, P.shape[1] // 4); P, good = P[2:H * 4:4, 2:Q * 4:4], good[2:H * 4:4, 2:Q * 4:4]
        D = np.full(ok.shape, 99); D[ok] = far; z = (r > 0)[:H, :Q] & good; L = np.stack([P[z], (r[:H, :Q][z] == 2), D[:H, :Q][z], st[:H, :Q][z]])
    return k, (ok.sum() * (4 * UMP * 1e-4) ** 2, st[ok].mean(), *np.percentile(F, (10, 50, 90)), *[(far <= t).mean() for t in (2, 4, 8)], (far > 16).mean(), L)
def auc(p, y): r = rankdata(p); n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)) if 0 < n < len(y) else np.nan
if __name__ == "__main__":
    N = [l.split("\t")[0] for l in open(S + "/sheets.tsv").read().split("\n")[1:] if l]; out = open(O, "w", newline="\n"); out.write("sheet\tcm2\tface\toff10\toff50\toff90\tin2\tin4\tin8\tnone16\n"); R = []
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))) as e:
        for k, r in e.map(one, N):
            if r: R.append(r); out.write(k + "".join("\t%.3f" % v for v in r[:9]) + "\n"); print(k, " ".join("%.2f" % v for v in r[:9]), flush=True)
    A = np.array([r[:9] for r in R]); print("ALL cm2 %.0f; weighted by area: soft3d's face %.3f; offset %s; nearest face within 2, 4, 8 voxels %s; none in 16 %.3f" % (A[:, 0].sum(), np.average(A[:, 1], weights=A[:, 0]), np.average(A[:, 2:5], 0, A[:, 0]).round(1), np.average(A[:, 5:8], 0, A[:, 0]).round(3), np.average(A[:, 8], weights=A[:, 0])))
    if LB:
        L = np.concatenate([r[9] for r in R], 1); p, y, d, st = L[0], L[1] > 0, L[2], L[3] > 0
        for n, z in [("all", d >= 0), ("with soft3d's face", st), ("without", ~st)] + [("nearest face %d to %d" % (i, j), (d >= i) & (d <= j)) for i, j in ((0, 1), (2, 3), (4, 5), (6, 8), (9, 16), (99, 99))]: print("AUC %-24s %.3f  points %d, ink %d; mean p on ink %.3f, blank %.3f" % (n, auc(p[z], y[z]), z.sum(), y[z].sum(), (p[z & y].mean() - 1) / 254, (p[z & ~y].mean() - 1) / 254))
