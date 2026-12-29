"""holdsheets.py folds J TIES OUT K .. | final J TIES OUT W K .. | graph J TIES OUT W K .. | score J TIES OUT K .. | join J TIES OUT W K .. | joint J TIES OUT W K .. | read J TIES OUT W K .. | pool CONTROL OUT ..: published sheets as knowledge: each held to one number of its own in the joined solve (docs/wsm.md, "Held by published sheets")
TIES/K.ties.npz: tiesolve.py's patches on each sheet and the pairs of neighbours on it. A pair in two units (units.py) asks for one number, weight W; it can still break. g137-s137 and every sheet that shares patches with it is never held and never judged.
Sheets that share 10 patches and over are one lot (the same papyrus found twice); lots are dealt into ten folds (seed 1231).
folds: for W 30, 100, 300, 1000 (WS) ten solves, one fold free in each; the free sheets' share off their commonest number against the solve without any hold. Folds 0 - 4 choose W, folds 5 - 9 judge (JUDGE=W: only then printed)
CLEAN=1 (the default): only patches within 1 cell of the mesh and at the commonest number of their sheet in their unit tie (TIES/K.near.npy: near J TIES PUBDIR K .. writes the distances)
graph: HOLD="0 1 2 3 4" (folds held): OUT/K.g, J/K.g with the ties of those folds as links of weight W: for a solve patch by patch, each slab alone. score: FREE="5 6 7 8 9", DIRS="d1 d2": the free sheets off in DIR/K.n against J/K.n
join: units built from J (a folder with the held solves as K.n and the blocks' solves beside them), the ties of the folds in HOLD between units, weight W: OUT.n, against BASE (numbers of the joined solve by links alone) on the free folds
joint: OUT.g, OUT.s: all slabs joined, patch by patch, from the numbers BASE on, with the ties of the folds in HOLD (for uwk solve); read: OUT.n against BASE on the free folds
final: fold 0 free, all else held: OUT.n, OUT-held.npz (patches held, sheets, lots, folds)"""
import sys, os, numpy as np
from multiprocessing import Pool
AV = sys.argv
if AV[1] == "near":
    from scipy.spatial import cKDTree
    sys.argv = ["eye.py"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import eye as Y; JD, TI, PUB = AV[2:5]
    for k in AV[5:]:
        z = np.load(f"{TI}/{k}.ties.npz"); I, S = z["i"], z["sheet"]; C = np.load(f"{JD}/{k}.geo.npz")["c"].astype("f8"); d = np.full(len(I), 9., "f4")
        for j, q in enumerate(z["names"]): x = np.nonzero(S == j)[0]; c = C[I[x]]; p, nn = Y.mesh(PUB, str(q)); w = (p[:, 0] > c[:, 0].min() - 20) & (p[:, 0] < c[:, 0].max() + 20); d[x] = np.nan_to_num(Y.off(cKDTree(p[w]), nn[w], c)[0], nan=9.)
        np.save(f"{TI}/{k}.near.npy", d); print(k, len(z["names"]), "sheets", flush=True)
    sys.exit()
if AV[1] == "pool":   # pool CONTROL OUT OUT ..: runs with one fold free each (read's -off.npz), each on its free fold, against the numbers before and against CONTROL's
    Z = [np.load(q + "-off.npz") for q in AV[2:]]; C = Z[0]; T = []
    for z in Z[1:]: assert (z["names"] == C["names"]).all(); q = (z["fold"] >= 0) & ~np.isin(z["fold"], z["hf"]); T.append(np.c_[z["lot"][q], z["b0"][q], C["r"][q], z["r"][q], z["size"][q]])
    T = np.concatenate(T); L = np.unique(T[:, 0], return_inverse=True)[1]; X = np.array([np.bincount(L, T[:, i]) for i in (1, 2, 3, 4)]); b = np.random.default_rng(0).integers(0, X.shape[1], (4000, X.shape[1])); e = lambda i, j: f"{(X[i] - X[j]).sum() / X[3].sum():+.4f} +- {((X[i] - X[j])[b].sum(1) / X[3][b].sum(1)).std():.4f}"
    print(f"{len(T)} free sheets in {X.shape[1]} lots, {X[3].sum() * 3.506e-6:.0f} cm2: off {X[0].sum() / X[3].sum():.4f} before, {X[1].sum() / X[3].sum():.4f} control, {X[2].sum() / X[3].sum():.4f} with the others held; against before {e(2, 0)}, against the control {e(2, 1)}"); [print(f"  lot {int(np.unique(T[:, 0])[i])}: {X[3, i] * 3.506e-6:.0f} cm2, off {X[0, i] / X[3, i]:.4f} {X[1, i] / X[3, i]:.4f} {X[2, i] / X[3, i]:.4f}") for i in np.argsort(-X[3])[:12]]; sys.exit()
W0, JD, TI, OUT = AV[1:5]; KS = sorted(map(int, AV[(6 if W0 in ("final", "graph", "join", "joint", "read") else 5):])); HW = float(AV[5]) if W0 in ("final", "graph", "join", "joint", "read") else 0; sys.argv = ["units.py", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import units as U
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
say = U.say; ref, unit, at, V, nu = U.build(JD, KS); n = len(ref); I, S, P, PS = [], [], [], []; nm = []
for i, k in enumerate(KS):
    z = np.load(f"{TI}/{k}.ties.npz"); b = [str(q) for q in z["names"]]; [nm.append(q) for q in b if q not in nm]; m = np.array([nm.index(q) for q in b]); I.append(z["i"].astype("i8") + at[i]); S.append(m[z["sheet"]]); P.append(z["pairs"][:, :2].astype("i8") + at[i]); PS.append(m[z["pairs"][:, 2]])
I, S, P, PS = (np.concatenate(q) for q in (I, S, P, PS)); ns = len(nm); M = coo_matrix((np.ones(len(I), "i4"), (S, I)), (ns, n)).tocsr(); X = (M @ M.T).toarray(); _, lot = connected_components(X >= 10, False); g = nm.index("paris3-g137-s137") if "paris3-g137-s137" in nm else -1; out = (X[g] > 0) if g >= 0 else np.zeros(ns, bool); u = np.unique(lot); f = np.random.default_rng(1231).permutation(len(u)) % 10; fold = f[np.searchsorted(u, lot)]; fold = np.where(out, -1, fold)
if "LOTS" in os.environ: z = np.load(os.environ["LOTS"]); m = {str(q): i for i, q in enumerate(z["names"])}; j = np.array([m[q] for q in nm]); lot, fold = z["lot"][j], z["fold"][j]; out = fold < 0; u = np.unique(lot)   # sheetlots.py's, one deal for the whole scroll
F = np.concatenate([np.load(f"{JD}/{k}.geo.npz")["faces"][z] for k, z in zip(KS, [np.load(f"{TI}/{k}.ties.npz")["i"] for k in KS])]).astype("f8")
say(f"{ns} sheets in {len(u)} lots, the largest {np.sort(np.bincount(lot))[::-1][:5]}; with g137-s137's papyrus, left out: {[nm[q] for q in np.nonzero(out)[0]]}"); key = I * ns + S; od = np.argsort(key); pos = lambda p, s: od[np.searchsorted(key[od], p * ns + s)]; _, cc = connected_components(coo_matrix((np.ones(len(P), "i1"), (pos(P[:, 0], PS), pos(P[:, 1], PS))), (len(I), len(I))), False)
A, B = unit[P[:, 0]].astype("i8"), unit[P[:, 1]].astype("i8"); T = (ref[P[:, 0]] - ref[P[:, 1]]).astype("i4"); inn = A == B; say(f"{len(P)} pairs of neighbours on sheets; inside one unit {inn.mean():.3f}, of these with two numbers {np.mean(T[inn] != 0):.5f}")
if os.environ.get("CLEAN", "1") == "1":   # patches within 1 cell of the mesh that carry the commonest number of their sheet in their unit: the others lie on the next leaf more often than not
    ds = np.concatenate([np.load(f"{TI}/{k}.near.npy") for k in KS]); gu = np.unique(np.c_[S, unit[I]], axis=0, return_inverse=True)[1].ravel(); x, y = np.unique(gu.astype("i8") * 400000 + ref[I] + 200000, return_inverse=True); c = np.bincount(y, F); b = np.zeros(gu.max() + 1); np.maximum.at(b, x // 400000, c); good = (abs(ds) < 1) & (c[y] == b[gu]); h = good[pos(P[:, 0], PS)] & good[pos(P[:, 1], PS)]; say(f"patches that may tie: {good.mean():.3f}; pairs {h.mean():.3f}, of those inside a unit with two numbers {np.mean(T[h & inn] != 0):.5f}"); P, PS, A, B, T, inn = (q[h] for q in (P, PS, A, B, T, inn))
def off(num):   # faces off the commonest number of their piece, a sheet
    q = num[I]; x, y = np.unique(cc.astype("i8") * 200000 + q + 100000, return_inverse=True); s = np.bincount(y, F); b = np.zeros(cc.max() + 1); np.maximum.at(b, x // 200000, s); pc = np.zeros(cc.max() + 1, int); pc[cc] = S; return np.bincount(S, F, ns) - np.bincount(pc, b, ns)
def held(j, w):   # fold j free
    g = ~inn & (fold[PS] >= 0) & (fold[PS] != j); return U.merge(np.r_[V[0], A[g]], np.r_[V[1], B[g]], np.r_[V[2], T[g]], np.r_[V[3], np.full(g.sum(), w)])
def run(q): j, w = q; o = U.solve(held(j, w), nu, O0.copy(), quiet=True); return j, w, off(ref + o[unit]), U.cost(o, V)
def tell(nm, js, R, base, what=""):   # free sheets of folds js, by lots
    q = np.nonzero(np.isin(fold, js))[0]; L = np.unique(lot[q], return_inverse=True)[1]; b = np.random.default_rng(0).integers(0, L.max() + 1, (4000, L.max() + 1)); Z = np.array([np.bincount(L, x[q]) for x in (base, R, size)]); print(f"{nm}: free sheets {len(q)} in {L.max() + 1} lots, {size[q].sum() * 3.506e-6:.0f} cm2: off {Z[0].sum() / Z[2].sum():.4f} -> {Z[1].sum() / Z[2].sum():.4f} ({(Z[1] - Z[0]).sum() / Z[2].sum():+.4f} +- {((Z[1] - Z[0])[b].sum(1) / Z[2][b].sum(1)).std():.4f}){what}", flush=True)
size = np.bincount(S, F, ns)
if W0 == "graph":
    os.makedirs(OUT, exist_ok=True); hf = [int(v) for v in os.environ["HOLD"].split()]; g = np.isin(fold[PS], hf)
    for i, k in enumerate(KS):
        m, c0, E, _ = U.J.graph(JD, k); q = g & (P[:, 0] >= at[i]) & (P[:, 0] < at[i + 1]); a, b = P[q].T - at[i]; e = np.zeros(q.sum(), E.dtype); e["a"], e["b"], e["w"] = np.minimum(a, b), np.maximum(a, b), HW
        with open(f"{OUT}/{k}.g", "wb") as f: f.write(b"uwv1 %d %d\n" % (m, len(E) + len(e))); np.fromfile(f"{JD}/{k}.n", "i4").tofile(f); E.tofile(f); e.tofile(f)
        say(f"slab {k}: {len(e)} ties of weight {HW:.0f} on folds {hf}")
    sys.exit()
if W0 == "score":
    al = lambda D: np.concatenate([np.fromfile(f"{D}/{k}.n", "i4") for k in KS]); js = [int(v) for v in os.environ["FREE"].split()]; ho = [j for j in range(10) if j not in js]; b0 = off(al(JD))
    for D in os.environ["DIRS"].split(): r = off(al(D)); h = np.isin(fold, ho); tell(D, js, r, b0, f"; held ones {b0[h].sum() / size[h].sum():.4f} -> {r[h].sum() / size[h].sum():.4f}")
    for i, k in enumerate(KS):   # what the vote's links cost
        E = U.J.graph(JD, k)[2]; f = lambda D: (lambda c: (E["w"].astype("f8") * abs(c[E["b"]] - c[E["a"]] - E["k"])).sum())(np.fromfile(f"{D}/{k}.n", "i4")); c = f(JD); print(f"  slab {k}: the links' cost {c:.0f};", ", ".join(f"{D} {f(D) / c - 1:+.4f}" for D in os.environ["DIRS"].split()))
    sys.exit()
if W0 in ("joint", "read"):
    hf = [int(v) for v in os.environ["HOLD"].split()]; js = [j for j in range(10) if j not in hf]; B0 = np.fromfile(os.environ["BASE"], "i4")
    if W0 == "joint":
        E, SL, _, _ = U.J.joined(JD, KS); g = np.isin(fold[PS], hf); a, b = P[g].T; e = np.zeros(g.sum(), U.J.LK); e["a"], e["b"], e["w"] = np.minimum(a, b), np.maximum(a, b), HW
        with open(OUT + ".g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, len(E) + len(e))); B0.tofile(f); E.tofile(f); e.tofile(f)
        np.clip(SL, 0, 4095).astype("i4").tofile(OUT + ".s"); say(f"{n} patches, {len(E)} links, {len(e)} ties")
    else:
        c = np.fromfile(OUT + ".n", "i4"); b0, r = off(B0), off(c); h = np.isin(fold, hf); tell("joined, patch by patch", js, r, b0, f"; held ones {b0[h].sum() / size[h].sum():.4f} -> {r[h].sum() / size[h].sum():.4f}"); np.savez(OUT + "-off.npz", b0=b0, r=r, size=size, fold=fold, lot=lot, names=np.array(nm), hf=np.array(hf)); d = c - B0; v, m = np.unique(d, return_counts=True); say(f"moved {1 - m.max() / n:.4f} of the patches"); np.savez_compressed(OUT + "-held.npz", i=I[np.isin(fold[S], hf)], sheet=S[np.isin(fold[S], hf)], names=np.array(nm), fold=fold, lot=lot)
    sys.exit()
if W0 == "join":
    hf = [int(v) for v in os.environ["HOLD"].split()]; js = [j for j in range(10) if j not in hf]; g = ~inn & np.isin(fold[PS], hf); X = U.merge(np.r_[V[0], A[g]], np.r_[V[1], B[g]], np.r_[V[2], T[g]], np.r_[V[3], np.full(g.sum(), HW)]); o = U.solve(X, nu, U.start(X, nu, np.bincount(unit, minlength=nu)), quiet=True); c = ref + o[unit]; c.astype("i4").tofile(OUT + ".n"); np.savez_compressed(OUT + "-held.npz", i=I[np.isin(fold[S], hf)], sheet=S[np.isin(fold[S], hf)], names=np.array(nm), fold=fold, lot=lot); say(f"{nu} units, ties broken {np.mean(o[B[g]] - o[A[g]] != T[g]):.4f}, the links' cost {U.cost(o, V):.0f}")
    if "BASE" in os.environ: b0 = off(np.fromfile(os.environ["BASE"], "i4")); r = off(c); h = np.isin(fold, hf); tell("joined", js, r, b0, f"; held ones {b0[h].sum() / size[h].sum():.4f} -> {r[h].sum() / size[h].sum():.4f}") if js else None
    sys.exit()
O0 = U.solve(V, nu, U.start(V, nu, np.bincount(unit, minlength=nu)), quiet=True); C0 = U.cost(O0, V); size = np.bincount(S, F, ns); a0 = off(ref + O0[unit]); say(f"without a hold: cost {C0:.0f}, off {a0[~out].sum() / size[~out].sum():.4f} of {size[~out].sum() * 3.506e-6:.0f} cm2")
if W0 == "folds":
    WS = [float(v) for v in os.environ.get("WS", "30 100 300 1000").split()]; JU = float(os.environ.get("JUDGE", 0)); js = range(5, 10) if JU else range(5); WS = [JU] if JU else WS; rng = np.random.default_rng(0)
    with Pool(int(os.environ.get("NP", 10))) as p: R = p.map(run, [(j, w) for w in WS for j in js], 1)
    np.savez_compressed(OUT + f"-folds{'J' if JU else ''}.npz", names=np.array(nm), lot=lot, fold=fold, size=size, base=a0, js=np.array([r[0] for r in R]), ws=np.array([r[1] for r in R]), off=np.array([r[2] for r in R]), cost=np.array([r[3] for r in R]), cost0=C0)
    for w in WS:
        d, s, l, hd, hs = [], [], [], [], []
        for j, w_, o, c in R:
            if w_ == w: q = np.nonzero(fold == j)[0]; d.append(np.c_[a0[q], o[q]]); s.append(size[q]); l.append(lot[q]); h = (fold >= 0) & (fold != j); hd.append([a0[h].sum(), o[h].sum(), size[h].sum(), c])
        d, s, l, hd = np.concatenate(d), np.concatenate(s), np.concatenate(l), np.array(hd); L = np.unique(l, return_inverse=True)[1]; Z = np.array([np.bincount(L, x) for x in (d[:, 0], d[:, 1], s)]); b = rng.integers(0, Z.shape[1], (4000, Z.shape[1])); e = ((Z[1] - Z[0])[b].sum(1) / Z[2][b].sum(1)).std()
        print(f"hold {w:.0f}, folds {js[0]} to {js[-1]}: free sheets {len(d)} in {Z.shape[1]} lots, {s.sum() * 3.506e-6:.0f} cm2: off {d[:, 0].sum() / s.sum():.4f} -> {d[:, 1].sum() / s.sum():.4f} ({(d[:, 1] - d[:, 0]).sum() / s.sum():+.4f} +- {e:.4f}); held ones {hd[:, 0].sum() / hd[:, 2].sum():.4f} -> {hd[:, 1].sum() / hd[:, 2].sum():.4f}; the links' own cost {hd[:, 3].mean() / C0 - 1:+.4f}")
else:
    o = U.solve(held(0, HW), nu, O0.copy(), quiet=True); c = ref + o[unit]; c.astype("i4").tofile(OUT + ".n"); (ref + O0[unit]).astype("i4").tofile(OUT + "-0.n"); np.savez_compressed(OUT + "-held.npz", i=I[fold[S] > 0], sheet=S[fold[S] > 0], names=np.array(nm), fold=fold, lot=lot); a = off(c); d = (c - ref - O0[unit]); v, m = np.unique(d, return_counts=True); say(f"hold {HW:.0f}: off, held sheets {a0[fold > 0].sum() / size[fold > 0].sum():.4f} -> {a[fold > 0].sum() / size[fold > 0].sum():.4f}, free tenth {a0[fold == 0].sum() / size[fold == 0].sum():.4f} -> {a[fold == 0].sum() / size[fold == 0].sum():.4f} of {size[fold == 0].sum() * 3.506e-6:.0f} cm2; moved against the most {1 - m.max() / n:.4f} of the patches; the links' own cost {U.cost(o, V) / C0 - 1:+.4f}")
