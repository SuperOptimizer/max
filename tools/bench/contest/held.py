"""held.py J UN STRIP OUT ALT ...: does a sheet keep the number of its turn when the scroll is counted again with some slabs left out (held.sh)? The grades of a strip say that the step from a point to the ground beside it is right; this layer says whether the turns around a point are numbered alike in every count. Numbers mean something only against each other, and far apart in a scroll two counts always differ somewhere (PHerc0358, six slabs: two counts set to agree on most of the ground agree on .4 to .7 of it). So the question is a near one: of all ground within R (1.2 mm: the winding net's cube) along each axis, the neighbouring turns with it, does at least .95 differ from the strip's count by the same number as the point itself?
OUT.held.u8 beside STRIP.g.u8: 0 nothing laid, else 1 .. 100: the share of that ground in percent, in the count where it is least; "turn held" is 95 and more. OUT.jump.u8: 1 within 2 mm of a jump, a line in the surface at which some count steps from one sheet to another and the strip does not. OUT.held.txt: shares by grade, by slab, along the strip and by height; jumps on trusted ground for 100 cm2.
UN: the strip's count (X.n with X-units.npz beside it: which slabs), ALT: the others' (without .n). TRUTH=X: a count that saw more slabs, to try the layer: is the held ground numbered alike there, and the rest?"""
import sys, os, numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
J, UN, S, OUT = sys.argv[1:5]; ALT = sys.argv[5:]; UM = float(os.environ.get("UM", 9.362)); L = open(OUT + ".held.txt", "w"); say = lambda *a: (print(*a, flush=True), print(*a, file=L))
def count(p): z = np.load(p + "-units.npz"); n = np.fromfile(p + ".n", "i4"); return {int(k): n[a:b] for k, a, b in zip(z["slabs"], z["at"][:-1], z["at"][1:])}
N = count(UN[:-2] if UN.endswith(".n") else UN); K = sorted(N); G = {k: np.load(f"{J}/{k}.geo.npz") for k in K}; G = {k: {e: z[e] for e in ("c", "v", "faces")} for k, z in G.items()}; W = {k: np.r_[g["faces"], np.zeros(len(N[k]) - len(g["faces"]))].astype("f8") for k, g in G.items()}; sh = lambda a, b: a / max(b, 1e-9)
def off(p):   # slab -> turns more than the strip's count, 0 on most of the ground
    A = count(p); A = {k: A[k] - N[k] for k in K if k in A}; v, i = np.unique(np.concatenate(list(A.values())), return_inverse=True); o = v[np.bincount(i.ravel(), np.concatenate([W[k] for k in A])).argmax()]; return {k: x - o for k, x in A.items()}
from scipy.ndimage import uniform_filter
def near(k, d):   # share of the ground around each patch that differs by the same number
    m = len(G[k]["c"]); q = (G[k]["c"] // 16).astype("i8"); q -= q.min(0); sh_ = q.max(0) + 1; q = np.ravel_multi_index(q.T, sh_); w = W[k][:m]; d = d[:m]; f = lambda v: uniform_filter(np.bincount(q, v, int(np.prod(sh_))).reshape(sh_), R // 16 * 2 + 1, mode="constant").ravel()[q]; t = f(w); o = np.zeros(len(N[k]), "f4"); u, c = np.unique(d[w > 0], return_counts=True)
    for v in u[c >= 50]: e = d == v; o[:m][e] = f(w * e)[e] / np.maximum(t[e], 1e-9)
    return o
R = int(1200 / (2 * UM) // 16 * 16); D = [off(p) for p in ALT]; KEEP = .95; H, A_ = {}, {}; X_ = [(k, i) for k in K for i, a in enumerate(D) if k in a]
with ThreadPoolExecutor(int(os.environ.get("NP", 8))) as P: Z = dict(zip(X_, P.map(lambda q: near(q[0], D[q[1]][q[0]]), X_)))
T = off(os.environ["TRUTH"]) if "TRUTH" in os.environ else {}
for k in K:
    A_[k] = np.min([Z[k, i] for i in range(len(D)) if (k, i) in Z], 0); H[k] = A_[k] >= KEEP; r = near(k, T[k]) >= KEEP if k in T else None; w = W[k]
    say(f"slab {k}: area held, by count", " ".join(f"{sh(w[Z[k, i] >= KEEP].sum(), w.sum()):.3f}" if (k, i) in Z else "-" for i in range(len(D))), f"in all {sh(w[H[k]].sum(), w.sum()):.3f}", *([] if r is None else [f"| numbered alike in the longer count: held ground {sh(w[H[k] & r].sum(), w[H[k]].sum()):.3f}, the rest {sh(w[~H[k] & r].sum(), w[~H[k]].sum()):.3f}, all {sh(w[r].sum(), w.sum()):.3f}"]))
if S == "-": raise SystemExit
h, w = (int(v) for v in open(S + ".txt").read().split()[:2]); q = float(open(S + ".txt").read().split()[4]); mm = q * 2e-3 * UM; g = np.fromfile(S + ".g.u8", "u1").reshape(h, w); X = np.memmap(S + ".xyz.f4", "f4", "r", shape=(h, w, 3)); a = mm * mm / 100
# the patch a point lies on: of the eight nearest middles the one whose plane it lies in, by slab; a slab reaches 372 cells, the next begins 308 on
at = np.cumsum([0] + [len(G[k]["c"]) for k in K]); C = np.concatenate([G[k]["c"] for k in K]); V = np.concatenate([G[k]["v"] for k in K]); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6); ok = np.concatenate([G[k]["faces"] > 0 for k in K]); ix = np.nonzero(ok)[0]; tree = cKDTree(C[ix], balanced_tree=False)
B = np.stack([np.concatenate([np.clip(a_[k][:len(G[k]["c"])], -99, 99) if k in a_ else np.full(len(G[k]["c"]), 127) for k in K]).astype("i1") for a_ in D] + [np.concatenate([np.clip(A_[k][:len(G[k]["c"])] * 100, 1, 100) for k in K]).astype("i1")], 1); E = np.zeros((h, w, len(D) + 1), "i1"); far = np.zeros((h, w), bool)
def part(c0):
    c1 = min(c0 + 256, w); m = (g[:, c0:c1] > 0); x = np.asarray(X[:, c0:c1])[m]; m[m] = np.isfinite(x[:, 0]); x = x[np.isfinite(x[:, 0])]
    if not len(x): return
    d, j = tree.query(x, 8, distance_upper_bound=40); j[~np.isfinite(d)] = 0; i = ix[j]; e = x[:, None] - C[i]; n = np.where(np.isfinite(d), abs((e * V[i]).sum(2)) * 4 + d, 1e9); b = n.argmin(1); r = np.arange(len(x)); E[:, c0:c1][m] = B[i[r, b]]; far[:, c0:c1][m] = n[r, b] > 60
with ThreadPoolExecutor(int(os.environ.get("NP", 8))) as P: list(P.map(part, range(0, w, 256)))
held = nd.median_filter(E[..., -1], 3); E = np.stack([nd.median_filter(E[..., i], 3) for i in range(len(D))], 2); kn = (g > 0) & ~far; R = np.zeros((h, w), bool)   # a jump: two points side by side, both laid, one step of the strip and another in some count (127: the slab is not in that count)
for ax in (0, 1): s = (slice(1, None), slice(None)) if ax == 0 else (slice(None), slice(1, None)); t = (slice(None, -1), slice(None)) if ax == 0 else (slice(None), slice(None, -1)); j = ((E[s] != E[t]) & (E[s] != 127) & (E[t] != 127)).any(2) & (g[s] > 1) & (g[t] > 1) & kn[s] & kn[t]; R[s] |= j; R[t] |= j
l, n = nd.label(nd.binary_dilation(R, iterations=2)); z = np.bincount(l[R], minlength=n + 1); ends = nd.find_objects(l); size = np.array([0.] + [np.hypot(*(s.stop - s.start - 4 for s in o)) * mm for o in ends]); big = size >= 3   # a jump counts from 3 mm on; shorter ones are single patches
R &= big[l]; near = nd.distance_transform_edt(~R) * mm <= 2 if R.any() else R; o = np.where(g > 0, np.where(far, 1, np.maximum(held, 1)), 0).astype("u1"); o.tofile(OUT + ".held.u8"); near.astype("u1").tofile(OUT + ".jump.u8"); no = o < 100 * KEEP; T3 = nd.maximum_filter(g == 3, 3); tb = np.unique(l[R & (g == 3)]); tb = tb[tb > 0]
for n_, v in (("trusted", 3), ("likely", 2), ("bridged", 1)): m = g == v; say(f"{n_}: {m.sum() * a:.0f} cm2, turn not held {sh((m & no).sum(), m.sum()):.3f} (less than half round it alike {sh((m & (o < 50)).sum(), m.sum()):.3f}, less than .8 {sh((m & (o < 80)).sum(), m.sum()):.3f}), within 2 mm of a jump {sh((m & near).sum(), m.sum()):.3f}")
A3 = (g == 3).sum() * a; say(f"jumps of 3 mm and more that touch trusted ground: {len(tb)}, {sh(len(tb) * 100, A3):.2f} for 100 cm2 of it; their length through trusted ground {(R & (g == 3)).sum() / 2 * mm / 10:.0f} cm, {sh((R & (g == 3)).sum() / 2 * mm / 10 * 100, A3):.1f} cm for 100 cm2; lengths 10 50 90 % {np.percentile(size[tb], [10, 50, 90]).round(1).tolist() if len(tb) else '-'} mm")
c = np.arange(w) * mm / 10; say("trusted ground not held, by tenths of the length from the core", " ".join(f"{sh(((g == 3) & no)[:, int(w * i / 10):int(w * (i + 1) / 10)].sum(), (g == 3)[:, int(w * i / 10):int(w * (i + 1) / 10)].sum()):.2f}" for i in range(10)))
z = np.where(g == 3, np.nan_to_num(np.asarray(X[..., 0])) * 2, 0); e = np.linspace(z[z > 0].min(), z.max(), 11); b = np.digitize(z, e); say("trusted ground not held, by tenths of the height, z", " ".join(f"{e[i]:.0f}: {sh(((b == i + 1) & no).sum(), (b == i + 1).sum()):.2f}" for i in range(10)))
