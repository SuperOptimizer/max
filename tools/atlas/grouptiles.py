"""grouptiles.py NUMBER OUT.json [HMIN HMAX]: groups of three or more letter-high shapes side by side (tools/p3ink/groups.py) on a strip's ink, mean of V3, V4 and Studio, core side against outer side, in tiles of 33 x 10 mm; run from the folder that holds strips/ (win.py)"""
import sys, os, json, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../p3ink", "strips"]
from groups import find; from win import Strip
N, O = sys.argv[1:3]; lo, hi = (float(v) for v in sys.argv[3:5]) if len(sys.argv) > 4 else (1.2, 3.2); s = Strip(N); f = s.f; um = s.um * 8e-3; W, h = int(round(33 / um)), int(round(10 / um)); T, L, w_, h_ = s.B.T
def tile(c, r):
    x0, x1, y0, y1 = c * f, (c + W) * f, r * f, (r + h) * f; a = np.clip(np.minimum(L + w_, x1) - np.maximum(L, x0), 0, None) * np.clip(np.minimum(T + h_, y1) - np.maximum(T, y0), 0, None)
    if a.sum() < .8 * W * h * f * f: return None
    o = {}
    for side in ("core", "outer"):
        v = s.get(c, c + W, r, r + h, side); v = v[:v.shape[0] // 2 * 2, :v.shape[1] // 2 * 2]; k = np.isfinite(v)
        if k.mean() < .8: return None
        q = np.where(k, v, 0).reshape(v.shape[0] // 2, 2, -1, 2); n = k.reshape(q.shape).sum((1, 3)); m = q.sum((1, 3)) / np.maximum(n, 1); g = find((m * 255).astype("f4"), n == 4, 127.5, hmin=lo, hmax=hi, px=9.362e-3 * 2); o[side] = [len(g), round(float((m[n == 4] > .5).mean()), 4)]
    return o
out = {}; R = int(((T + h_).max()) / f); C = int((L + w_).max() / f); at = [tuple(int(v) for v in a.split(",")) for a in sys.argv[5:]]
for c0, r0 in at: out[f"at {c0},{r0}"] = {f"{c0 + i * W},{r0 + j * h}": tile(c0 + i * W, r0 + j * h) for i in range(2) for j in range(2)}
out["tiles"] = {f"{c},{r}": t for c in range(700, C - W, W) for r in range(0, R - h + 1, h) if (t := tile(c, r))}; json.dump(out, open(O, "w"))
t = list(out["tiles"].values()); n = len(t); print("tiles", n, "cm2 %.0f" % (n * W * h * um * um / 100))
for side in ("core", "outer"): l = np.array([q[side][0] for q in t]); print(side, "yes %d = %.3f" % ((l >= 3).sum(), (l >= 3).mean()), "four or more", int((l >= 4).sum()), "marks %.4f" % np.mean([q[side][1] for q in t]))
for k in out:
    if k != "tiles": print(k, {a: b and {q: b[q][0] for q in b} for a, b in out[k].items()})
