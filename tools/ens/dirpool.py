"""dirpool.py NAME UM REF[+REF..]=CAND ..: dirjudge.py's shares over several places as one: thresholds place by place (reference's strongest tenth is its ink, its lower half blank; the candidate marks 2, 5, 10 % of the blank), errors from drawing squares of 4.8 mm of all places afresh. UM may be a list, one a place"""
import sys, numpy as np
from scipy import ndimage as nd
from dirjudge import get, kinds
name = sys.argv[1]; P = sys.argv[3:]; U = [float(x) for x in sys.argv[2].split(",")]; U = U * len(P) if len(U) == 1 else U; N = {1: "turn", 3: "slant", 2: "axis", 4: "none"}; F = (.02, .05, .1); C = {f: [] for f in F}
for a, um in zip(P, U):
    r, c = a.split("="); T, v = get(r), get(c); ok = np.isfinite(T) & np.isfinite(v); px = um / 1000; hi, lo = np.nanquantile(T, [.9, .5]); ink = np.nan_to_num(T) >= hi; bl = ok & (nd.distance_transform_edt(~ink) * px > .3) & (T <= lo); O, _ = kinds(ink, px); q = int(4.8 / px); h, w = T.shape; t = (np.arange(h)[:, None] // q) * (w // q + 1) + np.arange(w)[None] // q; n = t.max() + 1
    for f in F: th = np.quantile(v[bl], 1 - f); C[f].append(np.stack([[np.bincount(t[(O == k) & ok], (v[(O == k) & ok] > th).astype(float), n), np.bincount(t[(O == k) & ok], minlength=n)] for k in N], 0))
s = f"{name}: {len(P)} places"
for f in F:
    X = np.concatenate(C[f], 2); X = X[:, :, X[:, 1].sum(0) > 0]; n = X.shape[2]; rg = np.random.default_rng(0); D = np.array([np.bincount(rg.integers(0, n, n), minlength=n) for _ in range(1000)] + [np.ones(n, int)], float); R = [(D @ x[0]) / np.maximum(D @ x[1], 1) for x in X]; A = (D @ (X[1, 0] + X[2, 0])) / (D @ (X[1, 1] + X[2, 1])) - R[0]; d = R[2] - R[0]
    s += (f", {n} squares" if f == .02 else "") + f" | {f * 100:.0f} %: " + " ".join(f"{k} {r[-1]:.3f}" for k, r in zip(N.values(), R)) + f"; axis - turn {d[-1]:+.3f} +- {d[:-1].std():.3f}; axis and slant - turn {A[-1]:+.3f} +- {A[:-1].std():.3f}"
print(s)
