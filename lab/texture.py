"""texture.py SHEETS CT UM MAPS ORDERS.tsv SHEET,...: what counts as open air at a face, and texture's fall under faces that really have it: as facefall.py, but open means that the CT 4 to 9 voxels before the face is all under AIR, for several AIR (environment: AIR=94,98,102 MID=114, the grey level between papyrus and air; these are PHerc1585p's); prints the CT's histogram (smoothed profiles) first."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
SH = sys.argv[6].split(","); sys.argv = sys.argv[:6] + ["/dev/null"]; import facefall as F, numpy as np, json
from concurrent.futures import ProcessPoolExecutor
from facefall import *
def two(k):
    side = -1 if OD[k] == "rev" else 1; q = np.load(f"{M}/{k}.npz")["v3"]; m = mesh(f"{S}/{k}").astype(np.float64); px = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0] * UM / UMP; h, w = q.shape[0] // 4, q.shape[1] // 4
    y, x = np.meshgrid((np.arange(h) * 4 + 1.5) / px, (np.arange(w) * 4 + 1.5) / px, indexing="ij"); ok = lat(np.isfinite(m[..., 0]).astype(np.float32), y, x) > .999; mm = np.nan_to_num(m); c = np.stack([lat(mm[..., i], y, x) for i in range(3)], -1); c[~ok] = np.nan
    n, f, back, gap, st = stripseg.geometry(CT, c, ok, side); pr = profile(CT, c, normals(c), ok)[::side]; v = ok.astype(np.float32); W = np.maximum(ndi.gaussian_filter(v, 1.5), .05); s = np.stack([ndi.gaussian_filter(p * v, 1.5) / W for p in pr]); d = np.full(s.shape, -1e3, np.float32); d[2:-2] = (s[1:-3] + s[:-4]) / 2 - (s[3:-1] + s[4:]) / 2
    i, j = np.nonzero(st); K = np.rint(f[i, j]).astype(int) + 24; b = np.arange(4, 10)[:, None]; o = s[np.clip(K[None] + b, 0, 48), i, j].max(0); far = d[np.clip(K[None] - np.arange(5, 11)[:, None], 2, 46), i, j].max(0); inn = s[np.clip(K[None] - np.arange(3, 13)[:, None], 0, 48), i, j].min(0); near = s[np.clip(K[None] + np.arange(1, 7)[:, None], 0, 48), i, j].min(0)
    return np.histogram(np.concatenate([p[ok] for p in pr[::4]]), 64, (0, 256))[0], o, far, inn, d[K, i, j], near
if __name__ == "__main__":
    with ProcessPoolExecutor(8) as e: R = list(e.map(two, SH))
    h = sum(r[0] for r in R); print("CT by 4 grey levels, share in 1000:", " ".join(str(int(v)) for v in h * 1000 / h.sum())); o, far, inn, fall, near = (np.concatenate([r[i] for r in R]) for i in range(1, 6))
    np.savez(os.environ.get("NPZ", "out/texture.npz"), o=o, far=far, inn=inn, fall=fall, near=near)
    for A in [float(v) for v in os.environ.get("AIR", "94,98,102").split(",")]:
        g = (o < A); t = g & (inn > float(os.environ.get("MID", "114"))); print("open under %d: %.3f of faces; texture's greatest fall 50 75 90 95 99%%:" % (A, g.mean()), np.percentile(far[t], (50, 75, 90, 95, 99)).round(1), "(all, gaps behind too: %s)" % np.percentile(far[g], (50, 95)).round(1), "their own fall 5 25 50%:", np.percentile(fall[g], (5, 25, 50)).round(0), len(far[t]))
    for c in (15, 20, 25, 30, 35, 40, 50): print("fall over %d: %.3f of faces; lowest level within 6 voxels before them, 25 50 75%%:" % (c, (fall > c).mean()), np.percentile(near[fall > c], (25, 50, 75)).round(0))
