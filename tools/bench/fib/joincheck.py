"""joincheck.py THIN GAPS.json LINES.npz ... [> table on the last lines with TABLE=file]: are joins (join.py's OUT) right by PHerc0358's strip: the sheet 1 mm before and 1 mm after each join. Beside it the middles of lines without a join, the same distances apart"""
import sys, json, numpy as np, strip
from scipy.spatial import cKDTree
from strip import ang, wrap, sheets
strip.load(sys.argv[1], json.load(open(sys.argv[2]))["centre_line_z_y_x"]); W = 18; rng = np.random.default_rng(1); R = {True: [], False: []}; D = {True: [], False: []}
def one(p, a, b):   # the sheet on p[a - W:a] against p[b:b + W]
    if a < W or b + W > len(p): return None
    u = np.unwrap(ang(p[a - W:b + W]), period=1.); a0 = float(wrap(u[0])); u = u - u[0] + a0; q = p[a - W:b + W]; base = strip.base_at(q[:W], a0)
    if not np.isfinite(base): return None
    k = np.r_[0:W, len(q) - W:len(q)]; s = sheets(q[k], u[k], a0, base); v = []
    for w in (s[:W], s[W:]):
        w = w[np.isfinite(w)]
        if len(w) < .8 * W: return None
        n, c = np.unique(w, return_counts=True)
        if c.max() < .8 * W: return None
        v.append(n[c.argmax()])
    return v[1] - v[0]
nj = 0; tab = []
for f in sys.argv[3:]:
    F = np.load(f); gaps = []; free = []; tr = cKDTree(F["jat"]) if len(F["jat"]) else None
    for a, b, fa in zip(F["off"], F["off"][1:], F["fam"]):
        if fa != "H": continue
        p, j = F["pts"][a:b].astype("f8"), F["join"][a:b]; e = np.diff(np.r_[0, j.astype(int), 0]); s, t = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]
        for x, y in zip(s, t): gaps.append(y - x); nj += 1; v = one(p, x, y); (v is not None) and tab.append([v, *F["jf"][tr.query(p[max(x - 1, 0):y + 1].mean(0))[1]]]); (v is not None) and (R[True].append(v), D[True].append((y - x) * 6))
        if not len(s): free.append(p)
    for p in free:
        g = int(rng.choice(gaps)) if gaps else 14
        if len(p) > g + 2 * W: x = rng.integers(W, len(p) - g - W + 1); v = one(p, x, x + g); (v is not None) and (R[False].append(v), D[False].append(g * 6))
for k, t in ((True, f"joins ({nj} H in all)"), (False, "middles of unjoined lines")):
    r = np.array(R[k]); d = np.array(D[k]) * strip.VX; n = len(r)
    if n: print(f"{t}: both sides known {n}; one sheet {np.mean(r == 0):.3f} +- {np.sqrt(max(np.mean(r == 0) * np.mean(r != 0), 1 / n) / n):.3f}; by length", ", ".join(f"{lo}-{hi} mm {np.mean(r[m] == 0):.3f} ({m.sum()})" for lo, hi in ((0, .3), (.3, .8), (.8, 1.4), (1.4, 2.5)) if (m := (d >= lo) & (d < hi)).any()))
import os
if "TABLE" in os.environ: np.save(os.environ["TABLE"], np.array(tab))
