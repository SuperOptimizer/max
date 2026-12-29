"""detail.py OUT BASE ARM [ARM..]: how well maps keep the fine detail of drawn letters, on bench.py's slabs (OUT/UNIT.lab: n x 256 x 256, 0 unknown, 1 blank, 2 ink; 9.4 um a pixel). Fixed on 29 December 2026, 12:39 UTC, before a map was read with it.
ARM: NAME=PART[+PART..]: the plain mean of its parts. A part is a net's file OUT/UNIT.PART.map (v3, v4, st, st256: u8, 1 + 254 p, 0 not read) or a folder of `flat2d read` (UNIT.map, heads averaged). NAME alone: NAME=NAME. BASE is the arm the others are held against.
Three sets of pixels, each only where the label says ink or blank, every arm has an answer, and in the middle 128 x 128 of a slab (as bench.py):
  all     every such pixel;
  detail  those within .3 mm of a drawn stroke's edge, on both sides of it, the gaps inside letters, and what lies within .3 mm of a gap;
  gaps    the gaps themselves, as blank, against the ink within .3 mm of them: are holes and spaces still open?
A gap: ground without ink that lies in a hole of a stroke, or that a disc of .375 mm radius cannot reach from outside (the space between two strokes less than .75 mm apart).
For each: the area under the curve, ink against blank, a unit's pixels pooled, mean over the units; the blank marked at the cut where half of that set's ink is found; the paired difference to BASE with its error over the units (one scroll, one unit).
--units A,B: these alone. --apart A,B: units shown, but not in the means (0306b, 0343, 1451 are apart from the eleven in the second mean anyway).
RULE (for Studio at 256 against 128): AUC on `all` and on `detail`, for the mean of the three and for Studio alone, down by no more than .004 and by no more than two paired errors"""
import json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import binary_fill_holes, distance_transform_edt as edt
E, C = 32, 40; SETS = ("all", "detail", "gaps"); BINS = 1021; MID = np.s_[64:192, 64:192]; TEST = ("0306b", "0343", "1451")
def far(m): return edt(m) if not m.all() else np.full(m.shape, 1e9)   # each True pixel's way to the nearest False one
def sets(lab):
    """a slab's labels -> for each set (ink, blank), two masks"""
    ink = lab == 2; no = np.zeros_like(ink)
    if not ink.any(): return dict(all=(ink, lab == 1), detail=(no, no), gaps=(no, no))
    out = far(~ink); band = np.where(ink, far(ink), out) <= E; gap = ~ink & (binary_fill_holes(ink) | (far(out <= C) > C)); by = far(~gap) <= E if gap.any() else no; d = band | by
    return dict(all=(ink, lab == 1), detail=(ink & d, (lab == 1) & d), gaps=(ink & by, (lab == 1) & gap))
def part(out, p, u, n):
    if os.path.isdir(p): m = np.fromfile(f"{p}/{u}.map", "u1"); h = m.size // (n * 65536); m = m.reshape(n, h, 256, 256); return np.where((m > 0).all(1), m.mean(1, dtype="f4"), 0)
    return np.fromfile(f"{out}/{u}.{p}.map", "u1").reshape(n, 256, 256).astype("f4")
def unit(a):
    """a unit: for each set and arm the counts [ink, blank][BINS] of its pixels"""
    out, u, arms = a; L = np.fromfile(f"{out}/{u}.lab", "u1").reshape(-1, 256, 256); n = len(L); M = {}
    for k, P in arms: Q = [part(out, p, u, n) for p in P]; M[k] = np.where(np.min(Q, 0) > 0, np.mean(Q, 0), 0)
    ok = np.min(list(M.values()), 0) > 0; H = {(s, k): np.zeros((2, BINS)) for s in SETS for k in M}
    for i, l in enumerate(L):
        for s, V in sets(l).items():
            for j, m in enumerate(V):
                m = (m & ok[i])[MID]
                if m.any():
                    for k in M: H[s, k][j] += np.bincount(np.rint(M[k][i][MID][m] * 4).astype(int).clip(0, BINS - 1), minlength=BINS)
    return u, n, H
def auc(h): p, b = h; return float((p * (np.cumsum(b) - b / 2)).sum() / (p.sum() * b.sum())) if p.sum() > 200 and b.sum() > 200 else np.nan
def half(h): p, b = h; c = np.cumsum(p[::-1]); return float(100 * np.cumsum(b[::-1])[np.searchsorted(c, c[-1] / 2)] / b.sum()) if p.sum() > 200 and b.sum() > 200 else np.nan
def main(A):
    opt = lambda k: A[A.index(k) + 1].split(",") if k in A else []; only, apart = opt("--units"), opt("--apart"); A = [a for i, a in enumerate(A) if not a.startswith("--") and not (i and A[i - 1].startswith("--"))]
    out, *arms = A; arms = [(a.split("=", 1)[0], a.split("=", 1)[-1].split("+")) for a in arms]; U = only or sorted(f[:-4] for f in os.listdir(out) if f.endswith(".lab"))
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))) as e: R = {u: (n, H) for u, n, H in e.map(unit, [(out, u, arms) for u in U])}
    G = [("mean", [u for u in U if u not in apart])]; b = [u for u in G[0][1] if u not in TEST]; len(b) < len(G[0][1]) and G.append(("without the tests", b)); base = arms[0][0]; W = max(len(k) for k, _ in arms) + 2
    for s in SETS:
        print(f"\n== {s}: pixels of ink and blank, thousands: " + ", ".join(f"{u} {R[u][1][s, base][0].sum() / 1e3:.0f} {R[u][1][s, base][1].sum() / 1e3:.0f}" for u in U)); print(" " * W + " ".join(u.rjust(6) for u in U) + "".join("  | " + g for g, _ in G))
        for t, f, w in (("AUC", auc, ".3f"), ("blank marked where half the ink is found, %", half, ".1f")):
            print(t); V = {k: {u: f(R[u][1][s, k]) for u in U} for k, _ in arms}
            for k, _ in arms:
                o = k.ljust(W) + " ".join(format(V[k][u], w).rjust(6) for u in U)
                for g, L in G:
                    v = np.array([V[k][u] for u in L]); q = np.array([V[base][u] for u in L]); r = np.isfinite(v) & np.isfinite(q); d = (v - q)[r]; o += "  | " + (f"{v[r].mean():.4f}" if f is auc else f"{v[r].mean():.2f}") + ("" if k == base else f" ({d.mean():+.4f} +- {d.std(ddof=1) / len(d) ** .5:.4f}, {(d > 0).sum()} of {len(d)} up)" if len(d) > 1 else "")
                print(o)
if __name__ == "__main__": main(sys.argv[1:])
