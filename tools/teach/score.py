"""score.py PLACES MAPS [SCROLL (1451)]: the teachers against the labels, by the rule in docs/labels.md ("Teachers"): setting and cutoffs from 0841's groups, then once on SCROLL. MAPS/NAME/{v3,v4,m6,studio,canonical}.npz and
stos.npy as nets.py and stosrun.py wrote them. stos has depth: its value at a place is the greatest over 5 layers round the shift, and no layer order."""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from teachcmp import auc
I, O = sys.argv[1:3]; TS = sys.argv[3] if len(sys.argv) > 3 else "1451"; SH = [-6, -3, 0, 3, 6]; G = {}   # group -> dict: y, and for (net, order, shift) the points' values
for f in sorted(glob.glob(I + "/*.npz")):
    n = os.path.basename(f)[:-4]; q = np.load(f); lab, grp = q["lab"], q["grp"]; y, x = lab[:, 0], lab[:, 1]; V = {}
    for net in ("v3", "v4", "m6", "studio", "canonical"):
        if not os.path.exists(f"{O}/{n}/{net}.npz"): continue
        z = np.load(f"{O}/{n}/{net}.npz")
        for d in ("forward", "reverse"):
            for k, s in enumerate(z["shifts"]):
                m = z[d][k]; e = m.shape[0] / q["HW"][0] if net == "canonical" else 1.; V[net, d[0], int(s)] = m[np.minimum(((y - z["y0"]) * e).astype(int), m.shape[0] - 1), np.minimum(((x - z["x0"]) * e).astype(int), m.shape[1] - 1)] / 255.
    if os.path.exists(f"{O}/{n}/stos.npy"):
        v = np.load(f"{O}/{n}/stos.npy")
        for s in SH: V["stos", "-", s] = v[12 + s - 2:12 + s + 3, np.minimum(y // 2, v.shape[1] - 1), np.minimum(x // 2, v.shape[2] - 1)].max(0) / 255.
    for d in ("f", "r"):
        for s in SH:
            if all((t, d, s) in V for t in ("v3", "v4", "m6")): V["readers", d, s] = (V["v3", d, s] + V["v4", d, s] + V["m6", d, s]) / 3
    for g in (np.unique(grp) if "0841" in n else [None]):
        k = np.ones(len(lab), bool) if g is None else grp == g; G[n if g is None else f"{n}#{g}"] = {"y": lab[k, 2] == 1, **{a: b[k] for a, b in V.items()}}
A = {k: v for k, v in G.items() if "0841" in k and v["y"].sum() > 20 and (~v["y"]).sum() > 20}; B = {k: v for k, v in G.items() if TS in k}; BL = [k for k, v in B.items() if (~v["y"]).any()]
def cf(v, k, c): w = v[k] > c; return w[v["y"]].mean() if v["y"].any() else np.nan, w[~v["y"]].mean() if (~v["y"]).any() else np.nan
def prec(c, f): return .2 * c / (.2 * c + .8 * f) if c + f > 0 else np.nan   # a place where nothing is marked has no precision
def ms(x): x = np.array([t for t in x if np.isfinite(t)]); return x.mean(), x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else np.nan
print(len(A), "groups of 0841,", len(B), f"places of {TS},", len(BL), "with blank"); SET = {}
for net in ("v3", "v4", "m6", "readers", "studio", "stos", "canonical"):
    K = sorted({k for v in A.values() for k in v if k[0] == net and all(k in w for w in A.values())}, key=str); src = A
    if not K: K = []
    T = {k: ms([auc(v[k], v["y"]) for v in A.values()])[0] for k in K}
    if T: print("\n" + net, "0841 mean AUC:", "  ".join("%s%+d %.3f" % (k[1], k[2], T[k]) for k in K)); best = max(T, key=T.get)
    TB = {k: ms([auc(B[p][k], B[p]["y"]) for p in BL if k in B[p]]) for k in sorted({k for p in BL for k in B[p] if k[0] == net}, key=str)}
    if TB: print(net, TS, "mean AUC:", "  ".join("%s%+d %.3f+-%.3f" % (k[1], k[2], *TB[k]) for k in TB))
    if not T: continue
    R = []
    for c in np.arange(.02, .98, .01): x = [cf(v, best, c) for v in A.values()]; R.append((c, np.mean([a for a, _ in x]), np.nanmean([prec(*t) for t in x])))
    R = np.array(R); good = R[(R[:, 2] >= .9) & (R[:, 1] > .02)]; c = good[0, 0] if len(good) else (lambda r: r[r[:, 2].argmax(), 0] if len(r) else .5)(R[R[:, 1] >= .2]); blank = max([t for t in np.arange(0, .98, .01) if np.mean([(v[best][v["y"]] <= t).mean() for v in A.values()]) <= .05], default=0); SET[net] = best, c, blank; r = R[np.abs(R[:, 0] - c).argmin()]; print("   setting", best, "ink cutoff %.2f%s: coverage %.2f precision %.2f on 0841; blank under %.2f" % (c, "" if len(good) else " (.90 not reached)", r[1], r[2], blank))
print(f"\n{TS} at 0841's cutoffs, shift 0, its written side by the CT (the order named)"); 
def show(name, fn):
    C = [fn(B[p]) for p in B]; a = ms([t[0] for t in C]); b = ms([prec(*fn(B[p])) for p in BL]); f = [fn(B[p]) for p in BL]; m = np.nanmean(f, 0); print("   %-22s coverage %.2f+-%.2f over %d places; precision %.2f+-%.2f over the %d that have marks, %.2f of their means (blank called ink %.4f)" % (name, *a, len(C), *b, sum(x + y > 0 for x, y in f), prec(*m), m[1]))
VO = [n for n in ("readers", "studio", "stos", "canonical") if n in SET]
for net in SET:
    for d in ("f", "r"):
        k = (net, "-" if net == "stos" else d, 0)
        if d == "r" and net == "stos" or k not in next(iter(B.values())): continue
        show(f"{net} {d if net != 'stos' else ''}", lambda v: cf(v, k, SET[net][1]))
for i, a in enumerate(VO):
    for b in VO[i + 1:]:
        for d in ("f", "r"):
            ka, kb = ((t, "-" if t == "stos" else d, 0) for t in (a, b))
            if ka not in next(iter(B.values())) or kb not in next(iter(B.values())): continue
            def fn(v): w = (v[ka] > SET[a][1]) & (v[kb] > SET[b][1]); return w[v["y"]].mean() if v["y"].any() else np.nan, w[~v["y"]].mean() if (~v["y"]).any() else np.nan
            show(f"{a} & {b} {d}", fn)
# after the rule, for the proposal only: ink where two votes of the four agree, one of them at 9 um; blank where every vote is under its own blank cutoff (stos has none: under .5)
P = [n for n in VO if (n, "-" if n == "stos" else "r", 0) in next(iter(B.values()))]
def votes(v, i): return {n: v[(n, "-" if n == "stos" else "r", 0)] for n in P}
def two(v): w = {n: x > SET[n][1] for n, x in votes(v, 0).items()}; w = (sum(w.values()) >= 2) & (w["readers"] | w["studio"]); return w[v["y"]].mean() if v["y"].any() else np.nan, w[~v["y"]].mean() if (~v["y"]).any() else np.nan
print("\nnot in the rule, votes", P); show("two votes, r", two)
def bl(v): w = np.all([x < (.5 if n == "stos" else SET[n][2]) for n, x in votes(v, 0).items()], 0); return w[v["y"]].mean() if v["y"].any() else np.nan, w[~v["y"]].mean() if (~v["y"]).any() else np.nan
X = [bl(v) for v in B.values()]; a = ms([x for x, _ in X]); b = ms([y for _, y in X if np.isfinite(y)]); print("   blank where all are low: takes %.3f+-%.3f of the ink, %.2f+-%.2f of the blank" % (*a, *b))
