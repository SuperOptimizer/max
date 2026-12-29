"""axis.py OUT.json [SCROLL/SCAN:UM:Z,Z,.. ..]: a scroll's centre line from its scan alone, where nobody has drawn one. Without places: those of the judge's boxes (data/judgeboxes.tsv), and the check on scrolls whose line is known (their unwraps' or a drawn one: DIR/*/meta.json).
At each z a slab of the scan at some 35 um: the direction across the sheets at each spot (the picture's gradients, averaged over .4 mm), and the point from which these directions point away best: the largest mean of (direction . way from the point)^2 over 16 sectors, spots weighted by how clear their direction is. Places in level 0 voxels."""
import json, os, shutil, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "../atlas")]
import ct, v3box as B
def centre(g):   # one picture [Y, X], 0: nothing there -> the point, and how well the directions fit (1: all; .5: chance)
    m = g > 0; f = gaussian_filter(g.astype("f4"), 1); gy, gx = np.gradient(f); e = uniform_filter(m.astype("f4"), 5) > .99; gy, gx = gy * e, gx * e; a, b, c = (gaussian_filter(q, 6)[4::8, 4::8] for q in (gy * gy, gx * gx, gy * gx)); t = np.arctan2(2 * c, a - b) / 2; co = np.hypot(a - b, 2 * c) / (a + b + 1e-6); w = co ** 2 * (a + b > .2 * np.median((a + b)[a + b > 0])); Y, X = np.meshgrid(np.arange(w.shape[0]) * 8 + 4., np.arange(w.shape[1]) * 8 + 4., indexing="ij"); q = w > .02
    ny, nx, w, Y, X = np.cos(t)[q], np.sin(t)[q], w[q], Y[q], X[q]
    def fit(p):   # by 16 sectors round the point, each alike, an empty one 0: else a flat scroll's best point lies far off to one side of its sheets
        dy, dx = Y - p[0], X - p[1]; k = ((np.arctan2(dy, dx) / (2 * np.pi) + .5) * 16).astype(int).clip(0, 15); return float((np.bincount(k, w * (ny * dy + nx * dx) ** 2 / (dy * dy + dx * dx + 1e-6), 16) / np.maximum(np.bincount(k, w, 16), .002 * w.sum())).mean())
    yy, xx = np.nonzero(m); lo, hi = np.array([yy.min(), xx.min()], float), np.array([yy.max(), xx.max()], float); p = (lo + hi) / 2; s = (hi - lo) / 2 * .8
    for _ in range(7): G = [p + s * np.array([i, j]) for i in np.linspace(-1, 1, 9) for j in np.linspace(-1, 1, 9)]; p = max(G, key=fit); s = s * .35
    return p, fit(p)
def at(scan, um, z):   # the scan's name with its scroll, its level 0 voxel, a level 0 plane
    lv = max(0, round(np.log2(35 / um))); u = ct.ASH + scan.replace(".zarr", "").replace("/", "/volumes/", 1) + f".zarr/{lv}"; os.makedirs("/dev/shm/axis", exist_ok=True); d = tempfile.mkdtemp(dir="/dev/shm/axis"); sh = ct.meta(u, d + "/m")[0]; g = B.cut(u, d, [max(0, min(int(z / 2 ** lv) - 1, sh[0] - 3)), 0, 0], [3, sh[1], sh[2]], 6); shutil.rmtree(d); p, f = centre(g.mean(0)); return (p * 2 ** lv + 2 ** (lv - 1) - .5).tolist(), f
def main(out, D=None):
    H = os.path.dirname(os.path.abspath(__file__)); J = {}; R = json.load(open(out)) if os.path.exists(out) else {}
    for f in ("ways.npz", "ways-vct.npz"):
        Z = np.load(f"{H}/{f}", allow_pickle=True)
        for i, s in enumerate(Z["scan"]): J.setdefault((str(s).replace(".zarr", ""), float(Z["um"][i])), set()).add(float(Z["at"][i][0]) + 192)
    known = {}
    if D:   # DIR: the sources with an axis of their own
        import sources
        for n in sources.SRC:
            if os.path.exists(f"{D}/{n}/meta.json"): M = json.load(open(f"{D}/{n}/meta.json")); v = sources.SRC[n]["scans"][0]; A = np.array(M["axis"], float); known[n] = (sources.SRC[n]["scroll"] + "/" + v["scan"], M["um0"], A)
        for n, (s, um, A) in known.items(): J.setdefault((s, um), set()).update(np.linspace(A[0, 0], A[-1, 0], 5)[1:4])
    def one(j):
        (s, um), z = j
        try: return s, um, z, *at(s, um, z)
        except (Exception, SystemExit) as e: print(s, z, "failed:", repr(e)[:150], flush=True)
    with ThreadPoolExecutor(6) as e:
        for r in e.map(one, [(k, z) for k, v in J.items() for z in sorted(v)]):
            if r: s, um, z, p, f = r; R.setdefault(s, dict(um=um, axis=[]))["axis"].append([z, *p, round(f, 3)])
    for r in R.values(): r["axis"].sort()
    json.dump(R, open(out, "w"), indent=0); print(len(R), "scans"); E = []
    for n, (s, um, A) in known.items():
        for z, y, x, f in R.get(s, dict(axis=[]))["axis"]: d = np.hypot(y - np.interp(z, A[:, 0], A[:, 1]), x - np.interp(z, A[:, 0], A[:, 2])) * um / 1000; E.append(d); print(f"  {n:8s} plane {z:6.0f}: {d:4.1f} mm from the known axis, fit {f:.2f}")
    if E: print(f"against known axes: half within {np.median(E):.1f} mm, nine of ten within {np.quantile(E, .9):.1f}, {len(E)} places")
if __name__ == "__main__": main(*sys.argv[1:])
