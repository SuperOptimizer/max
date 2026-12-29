"""flatness.py read DIR | measure DIR [NAME] | PIC..: how true a strip's flat layout is (docs/wsm.md, "How true is the flat sheet"). DIR holds the public map (unroll.map.*, readmap.py, strip.json); read makes m.xyz.npy, m.g.npy ... of it.
measure: only over ground called trusted or likely, no air, from end to end of each way. The surface is taken every 4th node (.3 mm; a mean of 3 x 3 nodes, so that single points' noise adds no length), its lengths are summed along the way.
  stretch along | up: flat distance over distance on the surface, for ways of 1 mm, 5 mm, 2 cm: over 1, the picture is wider than the papyrus
  shear: 90 degrees less the angle on the surface between the picture's two directions, over 1 mm
Writes NAME.flat.npz (stretch and shear at 1 mm, every 4th node) and prints medians, the 5 and 95 % marks, and the shares over 2, 5, 10 %"""
import sys, os, json, numpy as np
from concurrent.futures import ThreadPoolExecutor
TP = ThreadPoolExecutor(int(os.environ.get("NT", 12))); Q = 4
def load(D, name="m"):
    X = np.load(f"{D}/{name}.xyz.npy", "r"); g = np.load(f"{D}/m.g.npy", "r"); air = np.load(f"{D}/m.air.npy", "r") if os.path.exists(f"{D}/m.air.npy") else None
    return X, g, air
def coarse(X, ok):   # every Q-th node, mean of the known ones of 3 x 3 (the node itself must be known): place in cells, nan where nothing
    h, w = ok.shape; R = np.arange(1, h - 1, Q); C = np.arange(1, w - 1, Q); O = np.full((len(R), len(C), 3), np.nan, "f4")
    def f(j):
        c = C[j]; s = np.zeros((len(R), len(c), 3), "f8"); n = np.zeros((len(R), len(c)), "f4")
        A = np.asarray(X[:, c[0] - 1:c[-1] + 2]); K = np.asarray(ok[:, c[0] - 1:c[-1] + 2]); q = c - c[0] + 1; m = A[np.ix_(R, q)]
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                v = A[np.ix_(R + a, q + b)]; k = K[np.ix_(R + a, q + b)] & (np.abs(v - m).max(2) < 6 * 1.5); s += np.where(k[..., None], v, 0); n += k
        O[:, j] = np.where(K[np.ix_(R, q)][..., None], s / np.maximum(n, 1)[..., None], np.nan)
    list(TP.map(f, np.array_split(np.arange(len(C)), 48))); return O
def ways(P, ax, n):   # length on the surface of the way over n coarse nodes along ax, at its start; nan if any of it is unknown
    d = np.linalg.norm(np.diff(P, axis=ax), axis=2); bad = ~np.isfinite(d); d = np.where(bad, 0, d); z = [(0, 0), (0, 0)]; z[ax] = (1, 0)
    c = np.cumsum(np.pad(d, z), ax, dtype="f8"); b = np.cumsum(np.pad(bad, z), ax, dtype="i4"); m = P.shape[ax]
    if m <= n: return np.zeros((0, 0))
    t = lambda a, i, j: np.take(a, np.arange(i, j), ax)
    return np.where(t(b, n, m) == t(b, 0, m - n), t(c, n, m) - t(c, 0, m - n), np.nan)
def marks(v, name, unit=""):
    v = v[np.isfinite(v)]
    if not len(v): print(f"  {name}: nothing"); return
    q = np.percentile(v, [1, 5, 50, 95, 99]); print(f"  {name}: median {q[2]:.4f}{unit}, 5 % {q[1]:.4f}, 95 % {q[3]:.4f} (1 % {q[0]:.3f}, 99 % {q[4]:.3f}); " + (f"off by over 2 % on {np.mean(abs(v - 1) > .02):.3f}, 5 % on {np.mean(abs(v - 1) > .05):.3f}, 10 % on {np.mean(abs(v - 1) > .1):.3f}" if not unit else f"over 2 on {np.mean(abs(v) > 2):.3f}, 5 on {np.mean(abs(v) > 5):.3f}, 10 on {np.mean(abs(v) > 10):.3f}") + f"; {len(v):,} ways", flush=True)
def measure(X, ok, um, out=None, say=True):   # um: a cell
    P = coarse(X, ok); step = Q * 4 * um / 1000   # mm between coarse nodes on the flat sheet
    F = {}
    for mm in (1, 5, 20):
        n = max(1, round(mm / step)); L = n * step * 1000 / um
        for ax, nm in ((1, "along"), (0, "up")):
            r = L / np.maximum(ways(P, ax, n), 1e-6); r[r > 1e5] = np.nan
            if say: marks(r, f"stretch {nm} over {n * step:.2f} mm")
            if mm == 1: F[nm] = r.astype("f4")
    n = max(1, round(1 / step)); a = P[:-n, n:] - P[:-n, :-n] + P[n:, n:] - P[n:, :-n]; b = P[n:, :-n] - P[:-n, :-n] + P[n:, n:] - P[:-n, n:]
    s = np.degrees(np.arcsin(np.clip((a * b).sum(2) / np.maximum(np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2), 1e-6), -1, 1)))
    if say: marks(s, "shear over 1 mm", " degrees")
    F["shear"] = s.astype("f4")
    if out: np.savez_compressed(out, **F)
    return P, F
if __name__ == "__main__":
    A = sys.argv[1:]; D = A[1]; NM = A[2] if len(A) > 2 else "m"
    if A[0] == "read":
        with open(f"{D}/unroll.map", "wb") as f:
            for p in sorted(x for x in os.listdir(D) if x.startswith("unroll.map.")): f.write(open(f"{D}/{p}", "rb").read())
        os.system(f"cd {D} && python3 readmap.py unroll.map m"); os.remove(f"{D}/unroll.map")
    else:
        X, g, air = load(D, NM); um = 2 * float(json.load(open(f"{D}/strip.json"))["um"]); ok = np.asarray(g) >= 2
        if air is not None and air.shape == ok.shape: ok &= np.asarray(air) == 0
        ok &= np.isfinite(np.asarray(X[..., 0])); print(f"{D} {NM}: {ok.sum() * (4 * um / 1e4) ** 2:,.0f} cm2 of trusted and likely ground, cell {um} um", flush=True); measure(X, ok, um, f"{D}/{NM}.flat.npz")
