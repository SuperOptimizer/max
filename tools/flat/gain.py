"""gain.py score FIT.json BANK.. [-- TITLE=FOLDER ..]      blends on our own unwraps, where a wide surround can be seen: BANKs of `LAB=.. cut.py` (drawn ink in .hand). FIT: tools/flat/blend.py --fit (an entry a scroll, FIT-NNNN.json if it is there); its extra nets must be among the TITLEs, a map a net (`flat2d read --sheet 1`).
gain.py pic OUT.jpg FIT.json BANK AT TITLE=FOLDER ..   panels for the eye (AT as pic.py's); env NOTE, PANELS "scan|WAY|less:WAY|eye:less:WAY..", SETTINGS=FILE (grey scales: written by the first picture, used by the next, so that two places are shown alike)
The ground's level: the median and the lower spread of a map over about 1 cm round every place, on ground that was read. `level`: the map less its level, over its spread; `less level`: only less it.
The picture for the eye (`eye`; never a label, never a teacher): in spreads over the median of the whole place (not of 1 cm): what is over FOOT stays only if it touches something over STRONG (two thresholds), marks under .15 mm2 go, and the grey runs from FOOT to the map's highest hundredth. Nothing in it knows of strokes or letters."""
import os, subprocess, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import blend
F2 = os.path.dirname(os.path.abspath(__file__)) + "/../../out/flat2d" + (".exe" if os.name == "nt" else ""); UM = 9.362; ST = 24
class Bank:
    """a bank's pieces as whole sheets, each pixel from the piece whose rim is farthest"""
    def __init__(s, b, folders=()):
        h = np.fromfile(b + ".idx", "<i8")[:6]; s.P, s.n = int(h[1]), int(h[3]); s.u = os.path.basename(b); T = [l.split("\t") for l in open(b + ".tsv").read().splitlines()[1:]]; s.t = np.array([[int(l[0]), int(l[1])] for l in T]); raw = np.frombuffer(subprocess.run([F2, "show", b], stdout=subprocess.PIPE, check=True).stdout, "u1").reshape(s.n, 4, s.P, s.P); s.scan = raw[:, 0]; s.M = {k: raw[:, i] for i, k in ((1, "v3"), (2, "v4"), (3, "st"))}
        for k, d in folders: s.M[k] = np.fromfile(f"{d}/{s.u}.map", "u1").reshape(s.n, -1, s.P, s.P)[:, 0]
        s.hand = np.fromfile(b + ".hand", "u1").reshape(s.n, s.P, s.P) if os.path.exists(b + ".hand") else None; a = list(range(s.n))
        def up(i):
            while a[i] != i: i = a[i]
            return i
        for i in range(s.n):
            for j in np.nonzero((abs(s.t[:i] - s.t[i]) <= s.P).all(1))[0]: a[up(i)] = up(int(j))
        g = {}; [g.setdefault(up(i), []).append(i) for i in range(s.n)]; s.sheets = list(g.values()); e = np.minimum(np.arange(s.P), np.arange(s.P)[::-1]); s.rim = np.minimum(e[:, None], e[None]) + 1
    def flat(s, a, I, box=None, joint=0):
        """joint: a gap of at most so many pixels between two pieces is drawn over by a straight line from side to side (pictures only: a scan of another voxel size, its pieces lie apart)"""
        y0, x0 = s.t[I].min(0) if box is None else (box[2], box[0]); y1, x1 = s.t[I].max(0) + s.P if box is None else (box[3], box[1]); c = np.zeros((y1 - y0, x1 - x0), a.dtype); f = np.zeros(c.shape, "i4"); on = np.zeros(c.shape, bool)
        for j in I:
            t, l = s.t[j]; p, q, r, w = max(t, y0), min(t + s.P, y1), max(l, x0), min(l + s.P, x1)
            if p >= q or r >= w: continue
            i = np.s_[p - t:q - t, r - l:w - l]; o = np.s_[p - y0:q - y0, r - x0:w - x0]; g = np.where(s.M["st"][j][i] > 0, s.rim[i], 0); m = g > f[o]; c[o][m] = a[j][i][m]; f[o][m] = g[m]; on[o] = True
        for c_, n_ in ((c, on), (c.T, on.T)) if joint else ():
            d = np.diff(n_.astype("i1"), axis=1); Y, X = np.nonzero(d == -1)
            for y, x in zip(Y, X):   # x: the last pixel of the piece before the gap
                e = np.flatnonzero(n_[y, x + 1:x + joint + 2])
                if len(e) and c_[y, x] and c_[y, x + 1 + e[0]]: w = int(e[0]) + 1; c_[y, x + 1:x + w] = np.linspace(float(c_[y, x]), float(c_[y, x + w]), w + 1)[1:-1]
            n_ |= c_ > 0
        return c
def level(x, ok, cm=1., K=16, E=4):
    """median and lower spread (median less the 16th hundredth) of x over a disc of about cm across, asked every E K pixels, between them by straight lines"""
    H, W = x.shape; h, w = -(-H // (K * E)) * E, -(-W // (K * E)) * E; v = np.full((h * K, w * K), np.nan, "f4"); v[:H, :W] = np.where(ok, x, np.nan); v = v.reshape(h, K, w, K).transpose(0, 2, 1, 3).reshape(h, w, -1)[:, :, ::37]; r = int(round(cm * 1e4 / UM / K / 2)); v = np.pad(v, ((r, r), (r, r), (0, 0)), constant_values=np.nan); m, s = np.zeros((h // E, w // E), "f4"), np.ones((h // E, w // E), "f4"); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; D = (yy ** 2 + xx ** 2 <= r * r)
    for i in range(h // E):
        for j in range(w // E):
            a, b = i * E + E // 2, j * E + E // 2; q = v[a:a + 2 * r + 1, b:b + 2 * r + 1][D].ravel(); q = q[np.isfinite(q)]
            if len(q) > 50: q = np.partition(q, (int(.16 * len(q)), len(q) // 2)); m[i, j] = q[len(q) // 2]; s[i, j] = max(m[i, j] - q[int(.16 * len(q))], .05)
            else: m[i, j] = np.nan
    if np.isnan(m).any() and np.isfinite(m).any(): i = ndi.distance_transform_edt(np.isnan(m), return_indices=True, return_distances=False); m, s = m[tuple(i)], s[tuple(i)]
    up = lambda a: ndi.zoom(np.nan_to_num(a), K * E, order=1, mode="nearest", grid_mode=True)[:H, :W]; return up(m), up(s)
FOOT, STRONG = [float(v) for v in os.environ.get("EYE", "3,5").split(",")]
def whole(X): x = np.concatenate([x.ravel()[::37] for x in X]); m = np.median(x); return float(m), max(float(m - np.percentile(x, 16)), .05)
def eye(z, ok, foot=FOOT, strong=STRONG, top=None):
    """z: spreads over the place's median. 0 .. 1, dark is ink"""
    top = top or max(float(np.percentile(z[ok], 99.5)) if ok.any() else strong, strong + .5); l, n = ndi.label((z > foot) & ok, np.ones((3, 3)))
    if not n: return np.zeros(z.shape, "f4")
    keep = np.zeros(n + 1, bool); keep[1:] = (ndi.maximum(z, l, np.arange(1, n + 1)) > strong) & (np.bincount(l.ravel(), minlength=n + 1)[1:] > .15e6 / UM ** 2); return np.where(keep[l], .15 + .85 * np.clip((z - foot) / (top - foot), 0, 1), 0).astype("f4")
def blends(X, names, fit, n3):
    o = blend.ways(X, n3, fit, None); d = {"mean of p (today)": blend.lo(1 + 254 * o["mean of p, three (today)"]), "mean of logits": o["mean of logits, three"], "weights, three": o["weights, three"]}
    if len(X) > n3: d["weights, all"] = o["weights, all"]; d["mean of logits, all"] = o["mean of logits, all"]
    return d
def main():
    a = sys.argv[1:]
    if a[0] == "score":
        i = a.index("--") if "--" in a else len(a); arms = [x.split("=", 1) for x in a[i + 1:]]
        for b in a[2:i]:
            B = Bank(b, arms); f = a[1].replace(".json", f"-{B.u[:5].rstrip('-')}.json"); f = f if os.path.exists(f) else a[1]; import json; J = json.load(open(f)); fit = blend.load(f); nm = [x.split("=")[0] for x in J["arms"]]; R = {}; ink = blank = 0
            G = {}; Q = []
            for I in B.sheets:
                h = B.flat(B.hand, I); M = {k: B.flat(v, I) for k, v in B.M.items()}; ok = np.all([m > 0 for m in M.values()], 0); lab = ok & (h > 0)
                if lab.sum() < 500: continue
                X = np.stack([blend.lo(M[k]) for k in nm]); V = {k + " alone": blend.lo(M[k]) for k in M} | blends(X, nm, fit, J["n3"]); L = {}
                for k, x in V.items():
                    G.setdefault(k, []).append(x[ok]); m, w = level(x, ok); L[k + ", level"] = (x - m) / w; L[k + ", less level"] = x - m
                for k, x in (V | L).items(): R.setdefault(k, []).append((x[lab & (h == 2)], x[lab & (h == 1)]))
                Q.append((V, ok, lab, h))
            for k in ("st alone", "mean of p (today)", "mean of logits", "mean of logits, all"):
                if k not in G: continue
                m, w = whole(G[k])
                for e in ((1, 3), (2, 3), (2, 4), (3, 4), (3, 5), (4, 6)):
                    for V, ok, lab, h in Q: y = eye((V[k] - m) / w, ok, *e); R.setdefault(f"eye {e[0]},{e[1]}: {k}", []).append((y[lab & (h == 2)], y[lab & (h == 1)]))
            if not R: print(B.u, "nothing drawn"); continue
            g = np.random.default_rng(1); n = len(next(iter(R.values()))); D = g.integers(0, n, (60, n)); E = {}; print(f"\n{B.u}: {n} sheets, {sum(len(x[0]) for x in R['st alone']) * 87.65e-8:.2f} cm2 of ink, {sum(len(x[1]) for x in R['st alone']) * 87.65e-8:.2f} of blank; fitted on {' '.join(J['units'])}")
            A = lambda v: blend.auc(np.concatenate([np.concatenate([x[0][::5], x[1][::5]]) for x in v]), np.concatenate([np.r_[np.ones(len(x[0][::5]), bool), np.zeros(len(x[1][::5]), bool)] for x in v]))[0]; E = {k: [A([v[i] for i in d]) for d in D] for k, v in R.items() if k[:3] != "eye"}
            for k, v in R.items():
                i, w = np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v])
                if k[:3] == "eye":
                    c = k.split(": ")[1]; r = (i > 0).mean(); q = lambda n: (lambda i, w: (w >= np.sort(i)[::-1][int(r * len(i))]).mean())(np.concatenate([x[0] for x in R[n]]), np.concatenate([x[1] for x in R[n]])); print(f"  {k:34s} finds {100 * r:5.1f} % of the ink, marks {100 * (w > 0).mean():5.1f} % of the blank; at the same ink the raw blend marks {100 * q(c):5.1f}")
                else: x = A(v); z = E[k]; o = lambda n: f"{x - A(R[n]):+.4f} +- {np.std(np.array(z) - np.array(E[n]))  :.4f}"; print(f"  {k:34s} AUC {x:.4f}  blank marked {100 * (w >= np.sort(i)[::-1][len(i) // 2]).mean():5.1f} %   less Studio {o('st alone')}   less today's mean {o('mean of p (today)')}")
    else:
        import json; from PIL import Image, ImageDraw, ImageFont
        out, f, b, at = a[1:5]; arms = [x.split("=", 1) for x in a[5:]]; B = Bank(b, arms); J = json.load(open(f)); fit = blend.load(f); nm = [x.split("=")[0] for x in J["arms"]]; (c, d), (p, q) = [[int(float(v) * 1e4 / UM) for v in s.split(":")] for s in at.split(",")]; pad = 600; box = (c - pad, d + pad, p - pad, q + pad); I = list(range(B.n)); M = {k: B.flat(v, I, box, 24) for k, v in B.M.items()}; ok = np.all([m > 0 for m in M.values()], 0); X = np.stack([blend.lo(M[k]) for k in nm]); V = {k: blend.lo(M[k]) for k in M} | blends(X, nm, fit, J["n3"]); sf = os.environ.get("SETTINGS"); S = json.load(open(sf)) if sf and os.path.exists(sf) else {}; had = bool(S); best = os.environ.get("BEST", "mean of logits, all"); C = {}
        for t in os.environ.get("PANELS", "scan|mean of p (today)|st|" + best + "|less:" + best + "|eye:less:" + best).split("|"):
            *k, w = t.split(":")
            if t == "scan": g = B.flat(B.scan, I, box, 24).astype("f4"); lo, hi = np.percentile(g[g > 0], (1, 99)); C["scan at the face"] = 255 * np.clip((g - lo) / (hi - lo), 0, 1); continue
            x = V[w]; n = {"st": "Studio alone", "v3": "Reader V3 alone", "v4": "Reader V4 alone"}.get(w, w)
            if "less" in k: m, _ = level(x, ok); x = x - m; n += ", less the ground's level"
            if "eye" in k:
                if t not in S: m, w = whole([x[ok]]); S[t] = [m, w, max(float(np.percentile((x[ok] - m) / w, 99.5)), STRONG + .5)]
                m, w, top = S[t]; y = eye((x - m) / w, ok, top=top); n += ": for the eye, not data"
            else:
                r = 1 / (1 + np.exp(-x))
                if t not in S: S[t] = [float(v) for v in np.percentile(r[ok], (50, 99))]
                y = np.clip((r - S[t][0]) / (S[t][1] - S[t][0]), 0, 1.08)
            C[n] = np.where(ok, 255 - 235 * y, 200)
        if sf and not had: json.dump(S, open(sf, "w"))
        k = int(os.environ.get("HALF", "2")); e = np.s_[pad:-pad, pad:-pad]; m = os.environ.get("MIRROR") == "1"; H, W = [v // k for v in next(iter(C.values()))[e].shape]; per = int(os.environ.get("ROW", "2")); G = 34; rows = -(-len(C) // per); im = Image.new("L", (per * (W + 12) + 12, rows * (H + G) + 40), 255); dr = ImageDraw.Draw(im)
        try: ft = ImageFont.truetype("arial.ttf", 20)
        except OSError: ft = ImageFont.load_default(20)
        for i, (t, y) in enumerate(C.items()): y = y[e][:, ::-1] if m else y[e]; o = (12 + i % per * (W + 12), i // per * (H + G)); dr.text((o[0], o[1] + 6), t, 0, ft); im.paste(Image.fromarray(y.clip(0, 255).astype("u1")).resize((W, H), Image.LANCZOS), (o[0], o[1] + G))
        y = rows * (H + G) + 14; dr.line((12, y, 12 + 5000 / UM / k, y), 0, 4); dr.text((24 + 5000 / UM / k, y - 12), "5 mm    " + os.environ.get("NOTE", f"{B.u[:5]} {at} cm"), 0, ft); im.save(out, quality=88); print(out, im.size)
if __name__ == "__main__": main()
