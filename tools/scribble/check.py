"""check.py SAVED.json RAW: what the page saved, done again here from the lines alone (another program, other arithmetic: distance fields and a shortest-path search of scipy's own). For each piece: the pixels the lines cover, the grown ground by kind, and how far the two agree"""
import json, sys, zlib, base64, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../atlas"); import painted
T, UM = 1536, 9.362
def dist(p):
    """distance of every pixel's middle from a line"""
    y, x = np.mgrid[:T, :T] + .5; d = np.full((T, T), 1e9); p = np.array(p, float).reshape(-1, 2); q = np.concatenate([p, p[-1:]]) if len(p) == 1 else p
    for (x0, y0), (x1, y1) in zip(q[:-1], q[1:]): l = (x1 - x0) ** 2 + (y1 - y0) ** 2 or 1; t = np.clip(((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / l, 0, 1); d = np.minimum(d, np.hypot(x - x0 - t * (x1 - x0), y - y0 - t * (y1 - y0)))
    return d
def again(d, raw):
    S = json.loads(zlib.decompress(base64.b64decode(d["lines"]))); m = np.zeros((T, T), "u1"); near = np.zeros((3, T, T), bool); v = d["veto_mm"] * 1000 / UM
    for s in S:
        e = dist(s["p"]); m[e <= s["w"] / 2] = s["k"]
        for k in (1, 2): near[k] |= (e <= s["w"] / 2 + v) & (s["k"] != k)
    p = painted.shown(f"{raw}/{d['id']}/p.png", d["source"]); g = np.zeros((T, T), "u1"); R = d["reach_mm"] * 1000 / UM
    e = np.bitwise_xor.accumulate(np.frombuffer(zlib.decompress(base64.b64decode(d["edits"])), "u1").reshape(T, T), 0) if d["edits"] else np.zeros((T, T), "u1")
    for k in (1, 2):
        ok = (m == 0) & (e == 0) & ~near[k] & (p > 0) & (p >= d["bar_ink"] * 254 if k == 1 else p <= d["bar_no_ink"] * 254 + 1); D = np.where(m == k, 0., np.inf)
        while True:   # (Bellman and Ford, all pixels at once)
            q = np.pad(D, 1, constant_values=np.inf); n = np.min([q[1 + a:T + 1 + a, 1 + b:T + 1 + b] + (1.4 if a and b else 1) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b], 0); N = np.where(ok, np.minimum(D, n), D); N[N > round(R * 5) / 5 + 1e-6] = np.inf
            if (N == D).all(): break
            D = N
        g[(D < np.inf) & (m != k)] = k
    return m, e, g
if __name__ == "__main__":
    for k, d in json.load(open(sys.argv[1])).items():
        if not d.get("marks"): continue
        M = painted.edits(d); m, e, g = again(d, sys.argv[2]); L = np.where(m > 0, m, e); a = np.where(M < 4, M, 0); iou = lambda x, y: float((x & y).sum() / max((x | y).sum(), 1)); print(k, "lines and paint the same on %.5f of their pixels;" % iou(a > 0, L > 0), "kinds the same:", bool((a[(a > 0) & (L > 0)] == L[(a > 0) & (L > 0)]).all()), "; grown ink %d px, here %d, shared %.4f; grown blank %d, here %d, shared %.4f" % ((M == 4).sum(), (g == 1).sum(), iou(M == 4, g == 1), (M == 5).sum(), (g == 2).sum(), iou(M == 5, g == 2)))
