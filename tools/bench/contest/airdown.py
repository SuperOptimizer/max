"""airdown.py O [NP 8]: where a laid strip lies on nothing. Writes O.air.u8 (1: the scan on the surface, O.ct.u8, is at air's grey or outside the scan's mask, over a patch wider than 1 mm) for all drawn ground, and makes such ground that was called trusted or most likely "bridged" in O.g0.u8, out of "sure", in place. So a reader who takes grades 2 and 3 never gets it, and the layer tells it from the other bridged ground.
Air's grey is the scan's own: the peak below papyrus in the boxes the strip was scanned from (raw3 beside O; else in the strip's bridged ground); the mark lies .35 of the way from it to the middle grey of trusted ground. The surface layer is smoothed over .25 mm first. Where air is only a shoulder in the boxes' greys, not a peak, the grey that tools/onface.py found in the strip's first stretch counts (work/grey.json). Refuses if over .12 of the followed papyrus would go.
Why: PHerc1667's outermost turns against the team's windings (27 December): the two differ mostly in thin rims and in lines drawn beside the scroll, and some of ours were marked as followed there. By eye on twelve patches by lot (1667): the lines run along the rims of holes and of torn sheets"""
import sys, os, glob, json, numpy as np
from multiprocessing import Pool
from scipy import ndimage as nd
O = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 8; h, w, Q = [f(open(O + ".txt").read().split()[i]) for f, i in ((int, 0), (int, 1), (float, 4))]; mm = Q * 2e-3 * float(os.environ.get("UM", 9.362)); GN = ".g0.u8" if os.path.exists(O + ".g0.u8") else ".g.u8"
m_ = lambda e, k="r": np.memmap(O + e, "u1", k, shape=(h, w)); W = 6000; E = int(3 / mm) + 2; R = max(int(round(.5 / mm)), 1); yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; D = yy ** 2 + xx ** 2 <= R * R
def greys():
    g, c = np.asarray(m_(GN)[::3, ::3]), np.asarray(m_(".ct.u8")[::3, ::3]); p = float(np.median(c[g == 3])); F = [f for f in sorted(glob.glob(os.path.dirname(os.path.abspath(O)) + "/raw3/*")) if os.path.getsize(f) > 1e4]; H = np.zeros(256)
    for f in np.random.default_rng(0).permutation(F)[:300]: H += np.bincount(np.fromfile(f, "u1")[::7], minlength=256)
    if not F: H += np.bincount(c[g == 1], minlength=256)
    H[:3] = 0; s = nd.gaussian_filter1d(H, 1.5); a = [i for i in range(8, int(.75 * p)) if s[i] >= s[i - 3:i + 4].max() and s[i] > 0]; q = os.path.dirname(os.path.abspath(O)) + "/work/grey.json"; assert a or os.path.exists(q), "no peak of air below papyrus"; a = max(a, key=lambda i: s[i]) if a else json.load(open(q))["air"]; return a, p, a + .35 * (p - a), len(F)
def part(q):
    x, T = q; s = slice(max(x - E, 0), min(x + W + E, w)); c, g = np.asarray(m_(".ct.u8")[:, s]), np.asarray(m_(GN)[:, s]); V = g > 0; v = V.astype("f4"); f = lambda k: nd.gaussian_filter(k, .25 / mm, truncate=3)
    low = (f(np.where(V, c, 0).astype("f4")) < T * np.maximum(f(v), .05)) & V; air = nd.binary_dilation(nd.binary_erosion(low, D, border_value=1), D) & low; k = slice(x - s.start, x - s.start + min(W, w - x)); air, g, c = air[:, k], g[:, k], c[:, k]
    m_(".air.u8", "r+")[:, x:x + W] = air; return [[int((air & (g == n)).sum()), int((air & (g == n) & (c <= 1)).sum()), int((g == n).sum())] for n in (3, 2, 1)]
if __name__ == "__main__":
    a, p, T, nf = greys(); open(O + ".air.u8", "wb").truncate(h * w)
    with Pool(NP) as P: n = np.array(P.map(part, [(x, T) for x in range(0, w, W)], 1)).sum(0)
    assert n[:2, 0].sum() <= .12 * n[:2, 2].sum(), f"too much of the strip lies on nothing: {n.tolist()}"
    A = m_(".air.u8"); L = [m_(e, "r+") for e in (GN, ".sure.u8") if os.path.exists(O + e)]
    for r in range(0, h, 64):
        m = (np.asarray(A[r:r + 64]) > 0) & (np.asarray(L[0][r:r + 64]) >= 2)
        if m.any():
            L[0][r:r + 64][m] = 1
            for q in L[1:]: q[r:r + 64][m] = 0
    k = mm * mm / 100; json.dump(dict(air=a, papyrus=p, mark=T, boxes=nf, cm2={g: [round(float(v) * k, 2) for v in q] for g, q in zip(("trusted", "likely", "bridged"), n)}), open(O + ".air.json", "w"))
    print(f"air's grey {a}, papyrus {p:.0f}, mark {T:.0f} ({nf} boxes of the scan). On nothing: " + ", ".join(f"{g} {q[0] * k:.1f} of {q[2] * k:.0f} cm2 ({q[0] / max(q[2], 1):.4f}; outside the mask {q[1] * k:.1f})" for g, q in zip(("trusted", "most likely", "bridged"), n)) + ". The first two are bridged now")
