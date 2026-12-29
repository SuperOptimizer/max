"""loss.py OLD NEW PICKED.npz UM OUT: the ground known in OLD (grades 2, 3) that NEW has not: what the patch that drew it was told by pick.py (rejected: a sheet off; undecided; good but hanging with nothing), whether it flickered in OLD, and in how large pieces it lies"""
import sys, numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
A, B, L, UM, O = sys.argv[1:6]; h, w = map(int, open(A + ".txt").read().split()[:2]); g = lambda o: np.load(o + ".g.npy", "r") if __import__("os").path.exists(o + ".g.npy") else np.memmap(o + ".g.u8", "u1", "r", shape=(h, w))
X = lambda o: np.load(o + ".xyz.npy", "r") if __import__("os").path.exists(o + ".xyz.npy") else np.memmap(o + ".xyz.f4", "f4", "r", shape=(h, w, 3)); GA, GB, XA, XB = g(A), g(B), X(A), X(B); Z = np.load(L); s, x = Z["pick"], Z["x"]; mm = (8 * float(UM) * 1e-4) ** 2; T = {}
def add(k, n): T[k] = T.get(k, 0) + n * mm
kind = np.zeros((h, w), "u1")
for c in range(0, w, 4096):
    e = min(c + 4096, w); a, b = np.asarray(GA[:, c:e]) > 1, np.asarray(GB[:, c:e]) > 1; P = np.asarray(XA[:, c:e]); d = np.zeros(a.shape, "u1"); r = np.linalg.norm(np.nan_to_num(np.diff(P, axis=1)), axis=2) > 6; d[:, 1:] |= r; d[:, :-1] |= r; r = np.linalg.norm(np.nan_to_num(np.diff(P, axis=0)), axis=2) > 6; d[1:] |= r; d[:-1] |= r; fl = nd.uniform_filter(d.astype("f4"), 7) >= 18 / 49 / 2
    add("known before", a.sum()); add("known after", b.sum()); add("new ground", (b & ~a).sum()); k = a & b; D = np.linalg.norm(np.nan_to_num(np.asarray(XB[:, c:e]) - P), axis=2) * 2; add("kept on the same sheet", (k & (D < 5)).sum()); add("kept, on another sheet now", (k & (D >= 5)).sum())
    lo = a & ~b; ry, cx = np.nonzero(lo)
    if not len(ry): continue
    kind[:, c:e][lo] = 1
    globals().setdefault("QQ", []).append((ry, cx + c, P[ry, cx], fl[ry, cx]))
R, C, Pp, F = (np.concatenate(v) for v in zip(*QQ)); N_ = Z["n"] / np.maximum(np.linalg.norm(Z["n"], axis=1, keepdims=True), 1e-6); tr = cKDTree(x)
def near(p):   # the patch that drew it: of the 12 nearest the one whose plane passes closest
    j = tr.query(p, 12, workers=16)[1]; v = p[:, None] - x[j]; off = np.abs((v * N_[j]).sum(2)); return j[np.arange(len(p)), (off + .15 * np.linalg.norm(v, axis=2)).argmin(1)]
i = np.concatenate([near(Pp[a:a + 200000]) for a in range(0, len(Pp), 200000)]); t = s[i]; cl = np.where(t <= -.3, 1, np.where(t > .3, 4, np.where(t == .25, 3, 2))); nm = {1: "rejected: a sheet off the one that stays", 2: "undecided", 3: "good, but hangs with nothing fixed", 4: "its patch stays, the map leaves it out (too far from a patch)"}
for k in nm:
    for f in (True, False): add(f"lost, {nm[k]}{', flickered' if f else ', lay still'}", ((cl == k) & (F == f)).sum())
lab, n = nd.label(np.asarray(kind) > 0, np.ones((3, 3))); z = np.bincount(lab.ravel())[1:] * mm; zz = z[lab[R, C] - 1]; still = ~F
for a, b, t_ in ((0, .01, "under 1 mm2"), (.01, .1, "1 to 10 mm2"), (.1, 1, "10 to 100 mm2"), (1, 1e9, "over 1 cm2")): g_ = (zz >= a) & (zz < b); add("lost, in pieces " + t_, g_.sum()); add("lost and lay still, in pieces " + t_, (g_ & still).sum())
kind[R, C] = cl + 4 * still; kind.tofile(O + ".u8")
for k, v in T.items(): print(f"{v:9.1f} cm2  {k}")
