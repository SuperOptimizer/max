"""votemark.py: the loop mark from the vote's own links (vvote.py with KEEPG=1: BOX/f-NAME-graph.npz), docs/wsm.md, "The mark on another scroll". As a program: votemark.py set | check | s0841 BOX...: set on b2, check on b1 and b4, then frozen on PHerc0841's boxes"""
import sys, os, subprocess, numpy as np
class Mark:
    def __init__(s, D, name="g4"):
        Z = np.load(f"{D}/f-{name}-graph.npz"); Q, L, c, P, s.lab = Z["Q"], int(Z["L"]), Z["c"], int(Z["P"]), Z["lab"]; ms = (c[Q["b"]] - c[Q["a"]] != Q["k"]) * Q["w"].astype("f8"); s.f = {}; q = Q[:L]; nb = np.unique(np.minimum(q["a"], q["b"]).astype("i8") * P + np.maximum(q["a"], q["b"])); a, b = nb // P, nb % P; pool = lambda v: v + np.bincount(a, v[b], P) + np.bincount(b, v[a], P); own = {}
        own["L"] = [np.bincount(q["a"], w[:L], P) + np.bincount(q["b"], w[:L], P) for w in (ms, Q["w"])]; own["T"] = [np.bincount(Q["b"][L:], w[L:], P) for w in (ms, Q["w"])]; own["LT"] = [u + v for u, v in zip(own["L"], own["T"])]
        for k, (m, w) in own.items(): m, w = pool(m), pool(w); s.f[k] = np.where(w > 0, m / np.maximum(w, 1e-9), np.nan)
        s.off = {k: ms[slice(*r)].sum() / Q["w"][slice(*r)].sum() for k, r in (("L", (0, L)), ("T", (L, None)))}
    def at(s, C, V):   # the patch in the place's cell, else the nearest within 6 voxels along the normal; -1 none
        o = np.full(C.shape[1], -1)
        for d in (0, 2, -2, 4, -4, 6, -6): i = np.floor((C + V * d) / 2).astype(int); g = ((i >= 0) & (i < np.array(s.lab.shape)[:, None])).all(0) & (o < 0); o[g] = s.lab[tuple(i[:, g])]
        return o
    def mark(s, C, V, form): p = s.at(C, V); return np.where(p >= 0, s.f[form][np.maximum(p, 0)], np.nan)
class Box:
    def __init__(s, D): B = [int(float(v)) for v in open(D + "/box.txt").read().split()[:6]]; s.D = D; s.o = np.array(B[::2]); s.n = np.array(B[1::2]) - s.o; N = np.load(D + "/norm.npy"); a, c = ((N[:, k].astype("f4") - 1) / 127 - 1 for k in (0, 1)); v = np.stack([1 - abs((a + c) / 2) - abs((a - c) / 2), (a + c) / 2, (a - c) / 2]); s.nv = v / np.linalg.norm(v, axis=0); s.pap = N[:, 0] > 0; s.pl = N[:, 2]
    def nrm(s, C): return s.nv[(slice(None),) + tuple(np.clip((C[i] // k).astype(int), 0, m - 1) for i, (k, m) in enumerate(zip((8, 4, 4), s.pap.shape)))].astype("f8")
    def places(s, m, rng): z, y, x = np.nonzero(s.pap & (s.pl > 127)); C = np.stack([z * 8 + 4., y * 4 + 2., x * 4 + 2.]); g = np.nonzero(((C > 26) & (C < s.n[:, None] - 26)).all(0))[0]; return C[:, rng.choice(g, m, replace=False)]
key = lambda C: (lambda k: k[0] * 100 + k[1] * 10 + k[2])((C // 128).astype(int)); q9 = lambda m: np.where(np.isfinite(m), m, 9.)
def faults(D, fld):   # in a directory of its own, so that nothing else's fault file is touched
    M = D + "-m"; os.makedirs(M, exist_ok=True)
    for f in ("box.txt", "ct.u8", "norm.npy", "fit-sp.u8", "fit-t1.u8", "fit-t2.u8", "fit-t3.u8", "fit-t4.u8", "fit-t5.u8"):
        if not os.path.exists(f"{M}/{f}"): os.link(f"{D}/{f}", f"{M}/{f}")
    o = f"{M}/faults-{fld}.npz"
    if not os.path.exists(o): subprocess.run([sys.executable, "-W", "ignore", "max/tools/bench/faults.py", M, "new", "--field", f"{D}/f-{fld}.npz"], check=True, stdout=subprocess.DEVNULL); os.replace(M + "/faults-new.npz", o)
    return np.load(o)
def read(Ds, form, cut, fib, rng, name="g4"):   # one row a box, then all: share trusted, faults there over the mean; fibres wrong, trusted and not
    R, FB = [], {"H": [], "V": []}; fz = np.load(fib); pts, fo, fam = fz["pts"], fz["off"], fz["fam"]; cid = np.repeat(np.arange(len(fo) - 1), np.diff(fo)); st = 33
    for i, D in enumerate(Ds):
        x, m = Box(D), Mark(D, name); C = x.places(40000, rng); F = faults(D, name); A = F["at"].T; t, tf = (q9(m.mark(Q, x.nrm(Q), form)) <= cut for Q in (C, A)); R.append((1000 * i + key(C), t, 1000 * i + key(A), tf)); Z = np.load(f"{D}/f-{name}.npz"); S = np.where(Z["num"] > -32768, Z["num"] + Z["phi"].astype("f4") / 254, np.nan); p = pts - x.o; inn = ((p > 4) & (p < x.n - 4)).all(1); at = lambda P: S[tuple(np.clip(np.rint((P.T - 1) / 2).astype(int), 0, (x.n // 2 - 1)[:, None]))]
        print(f"  {os.path.basename(D)}: links missed {m.off['L']:.4f}, votes {m.off['T']:.4f}; faults {A.shape[1]}, {A.shape[1] / F['run'].sum() * 10:.3f} a cm; no patch near {np.mean(m.at(C, x.nrm(C)) < 0):.3f}", flush=True)
        for f in "HV":
            k = np.arange(len(p) - st); k = k[inn[k] & inn[k + st] & (cid[k] == cid[k + st]) & (fam[cid[k]] == f)]; k = rng.choice(k, min(len(k), 20000), replace=False) if len(k) else k
            if len(k): Q = p[k + st // 2].T.astype("f8"); e = abs(at(p[k]) - at(p[k + st])); FB[f].append((q9(m.mark(Q, x.nrm(Q), form)) <= cut, np.where(np.isfinite(e), e, 9) > .5, cid[k] + i * 10 ** 8)); print(f"    fibres {f}: {len(k)} pairs, wrong {FB[f][-1][1].mean():.3f}, trusted {FB[f][-1][0].mean():.3f}")
    def show(r, nm): U = np.unique(np.concatenate([np.r_[a[0], a[2]] for a in r])); n = len(U); g = lambda k, m: np.bincount(np.searchsorted(U, k), m * 1., n); v = [sum(g(a[j], a[j + 1] == b) for a in r) for j, b in ((0, 1), (2, 1), (0, 0), (2, 0))]; f = lambda c: (c[1] / c[0]) / ((c[1] + c[3]) / (c[0] + c[2])); G = rng.integers(0, n, (400, n)); a, e = f([x.sum() for x in v]), np.nanstd(f([x[G].sum(1) for x in v])); print(f"  {nm}: trusted {v[0].sum() / (v[0] + v[2]).sum():.3f} of the papyrus, faults a place there over the mean {a:.3f} +- {e:.3f}, with two errors {a + 2 * e:.3f}"); return a, e
    if len(Ds) > 1: [show([r], os.path.basename(D)) for r, D in zip(R, Ds)]
    show(R, "all")
    for f, z in FB.items():
        if not z: continue
        t, w, c = (np.concatenate([a[k] for a in z]) for k in range(3)); u = np.unique(c, return_inverse=True)[1]; n = u.max() + 1; v = [np.bincount(u, a, n) for a in (t, t & w, ~t, ~t & w)]; G = rng.integers(0, n, (300, n)); d = lambda c: c[1] / c[0] - c[3] / c[2]; s = np.array([d([x[g].sum() for x in v]) for g in G]); print(f"  fibres {f}: wrong where trusted {w[t].mean():.3f}, elsewhere {w[~t].mean():.3f}: {w[t].mean() - w[~t].mean():+.3f} +- {np.nanstd(s):.3f}")
if __name__ == "__main__":
    rng = np.random.default_rng(15); md = sys.argv[1]
    if md == "set":
        D = "data/v8/b2"; x, m = Box(D), Mark(D); C = x.places(40000, rng); A = faults(D, "g4")["at"].T; best = None
        for form in ("L", "T", "LT"): a, f = (q9(m.mark(Q, x.nrm(Q), form)) for Q in (C, A)); cut = np.sort(a)[len(a) // 2 - 1]; s = (a <= cut).mean(); r = (f <= cut).mean() / s; print(form, f"cut {cut:.4f}, share {s:.3f}, faults a place there over the mean {r:.3f}"); best = min(best or (9,), (r, form, float(cut)))
        np.savez("data/conf/votemark.npz", form=best[1], cut=best[2]); print("frozen:", best[1:])
    else:
        Z = np.load("data/conf/votemark.npz"); form, cut = str(Z["form"]), float(Z["cut"]); print("form", form, "cut", cut)
        if md == "check": read(["data/v8/b1", "data/v8/b4"], form, cut, "data/fib/all.npz", rng)
        else: read(["data/s0841/" + b for b in sys.argv[2:]], form, cut, "data/s0841/fib.npz", rng)
