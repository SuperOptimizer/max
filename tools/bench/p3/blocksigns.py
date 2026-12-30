"""blocksigns.py find J K [K ..] | turn J NEW K [K ..] | look J PNG K [K ..]: blocks of the reading whose phase has the wrong sign (docs/wsm.md, "Turned blocks"). v3 gives each window its phase only up to sign, uw vote settles the signs along a tree of links between windows, and one wrong link turns a whole block: there the patches' normals point to the core and the links to the next sheet count backwards, so the block is lost to the count or laid mirrored.
find: J/K.sgn.npz: s, for each patch 1 as read or -1 turned. Along a sheet neighbours look the same way (links with count 0 or 1: for them; count 0, side by side and looking opposite ways: against; a hairpin, one above the other, says nothing); patches in one box of BOX cells (38.5, half a window's step) are read by the same windows and hold together a little (LAM); and weakly (EPS) outward from the core's line, umb0.txt. Scraps too small to have a direction go with what they are linked to. Needs K.g, K.s, K.geo.npz.
turn: NEW holds J's sets with the turned patches put right: normals, relief, fibre directions, links and what two slabs share; slabs of which less than LEAST (.005) of the ground is turned stay as they are, by their very files. Solves (K.n, K.mid.npz, K.num.npz) come along only where nothing changed in the slab or beside it. A link between a patch turned and one not stays when it runs along one sheet and both lie at one depth.
look: the middle of each slab, green outward and red inward: as read, with the signs found, and what was turned (red).
find prints, for each pair of slabs, how much of the 64 planes read twice looks the same way in both: first with each slab solved by itself, so that this judges it; then slab and neighbours are told each other's signs, in ROUNDS (3)"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as Q
EPS, NEG, LAM, BOX, LEAST = (float(os.environ.get(a, b)) for a, b in (("EPS", .0003), ("NEG", 3), ("LAM", .1), ("BOX", 38.5), ("LEAST", .005)))
def unit(v): l = np.linalg.norm(v, axis=1); return v / np.maximum(l, 1e-3)[:, None], l
def find(J, k, near=()):   # near: slabs whose signs count as known where they share planes with this one
    from scipy.sparse import coo_matrix
    _, _, e, S = Q.graph(J, k); t = Q.net(e, S); z = np.load(f"{J}/{k}.geo.npz"); c, F = z["c"], z["faces"].astype("f8"); v, vl = unit(z["v"]); q = len(c); good = (F > 10) & (vl > 40); g = (e["a"] < q) & (e["b"] < q); E = e[g]; g &= (np.abs(t) < 2) & (e["w"] > 1); e, t = e[g], t[g]; g = good[e["a"]] & good[e["b"]]; e, t = e[g], t[g]
    a, b = e["a"].astype("i8"), e["b"].astype("i8"); w = np.minimum(e["w"].astype("f8"), 60); d = (v[a] * v[b]).sum(1); D = c[b] - c[a]; r = np.maximum(np.linalg.norm(D, axis=1), 1e-3); f = (abs((D * v[a]).sum(1)) + abs((D * v[b]).sum(1))) / 2 / r
    neg = (d < -.4) & (t == 0) & (f < .6) & (r > 6); g = (d > .4) | neg; a, b, j, neg = a[g], b[g], np.where(neg, -w * NEG, w)[g] * abs(d[g]), neg[g]
    U = np.loadtxt("umb0.txt"); R = c[:, 1:] - np.stack([np.interp(c[:, 0] * 2, U[:, 0], U[:, i]) / 2 for i in (1, 2)], 1); out = np.where(good, (R * v[:, 1:]).sum(1) / np.maximum(np.linalg.norm(R, axis=1), 30), 0)
    T = Q.T[k]; bi = np.floor((c - np.array([T[0], T[1], T[3]]) / 2) / BOX).astype("i8"); bi -= bi.min(0); m = bi.max(0) + 1; bn = np.unique((bi[:, 0] * m[1] + bi[:, 1]) * m[2] + bi[:, 2], return_inverse=True)[1]; N = q + bn.max() + 1
    md = (np.bincount(a, abs(j), q) + np.bincount(b, abs(j), q))[good].mean(); G = np.where(good, np.minimum(F, 200) / 200, 0); jb = LAM * md * G; p = np.arange(q); A = coo_matrix((np.r_[j, j, jb, jb], (np.r_[a, b, p, q + bn], np.r_[b, a, q + bn, p])), (N, N)).tocsr(); h = np.r_[out * G * EPS * md, np.zeros(N - q)]; dg = np.asarray(abs(A).sum(1)).ravel()
    for m in near: lo, hi = min(k, m), max(k, m); i, i2, d, w = both(J, lo); i, i2 = (i, i2) if lo == k else (i2, i); w = np.minimum(w, 60) * abs(d) * good[i]; h += np.bincount(i, w * np.sign(d) * np.load(f"{J}/{m}.sgn.npz")["s"][i2], N); dg += np.bincount(i, w, N)
    D_ = dg + EPS * md; x = np.zeros(N); r = h.copy(); y = r / D_; pp = y.copy(); rz = r @ y; h0 = rz
    for i in range(2000):
        Ap = D_ * pp - A @ pp; al = rz / (pp @ Ap); x += al * pp; r -= al * Ap; y = r / D_; o = r @ y
        if o < 1e-8 * h0: break
        pp = y + o / rz * pp; rz = o
    s = np.where(x < 0, -1., 1.); sets = [np.arange(0, q, 2), np.arange(1, q, 2), np.arange(q, N)]
    for i in range(20):
        ch = 0
        for u in sets: fl = u[(A[u] @ s + h[u]) * s[u] < -1e-9]; s[fl] *= -1; ch += len(fl)
        if not ch: break
    s = np.where(good & (np.bincount(a, minlength=q) + np.bincount(b, minlength=q) > 0), s[:q], 0); L = coo_matrix((E["w"], (E["a"], E["b"])), (q, q)).tocsr(); L = L + L.T
    for i in range(8): u = np.nonzero(s == 0)[0]; s[u] = np.sign(L[u] @ s)   # scraps, a third of all patches, go with what they are linked to
    s[s == 0] = 1; W = abs(j).sum(); g = lambda m: (F * good * m).sum() / (F * good).sum()
    np.savez(f"{J}/tmps{k}.npz", s=s.astype("i1")); os.replace(f"{J}/tmps{k}.npz", f"{J}/{k}.sgn.npz"); return f"slab {k}: ground looking outward {g(out > 0):.3f}, with the signs found {g(out * s > 0):.3f}; turned {g(s < 0):.4f}; links against, of all weight: {abs(j[neg]).sum() / W:.5f}, then {abs(j[s[a] * s[b] * j < 0]).sum() / W:.5f}"
def sg(J, k): z = np.load(f"{J}/{k}.sgn.npz")["s"]; F = np.load(f"{J}/{k}.geo.npz")["faces"]; return np.ones_like(z) if F[z < 0].sum() < LEAST * F.sum() else z
def both(J, k):   # what slabs K and K + 1 both hold (a patch here, one there, by their cells): cosine of their directions, cells
    z = np.load(f"{J}/{k}.npz"); (u, l), (v, m) = (unit(np.load(f"{J}/{i}.geo.npz")["v"]) for i in (k, k + 1)); g = (z["oc"] >= 16) & (l[z["oa"]] > 40) & (m[z["ob"]] > 40); i, j, w = z["oa"][g], z["ob"][g], z["oc"][g]; d = (u[i] * v[j]).sum(1); g = abs(d) > .7; return i[g], j[g], d[g], w[g]
def alike(J, k, a, b):   # share of it that looks the same way in both, as read and with signs a and b
    i, j, d, w = both(J, k); f = lambda d: w[d > 0].sum() / w.sum(); return f(d), f(d * a[i] * b[j])
def pairs(J, ks): return "\n".join("slabs %d and %d: one way %.4f as read, %.4f with the signs found" % (k, k + 1, *alike(J, k, sg(J, k), sg(J, k + 1))) for k in ks if k + 1 in ks and "oa" in np.load(f"{J}/{k}.npz"))
def turn(J, O, k, ks):
    s = sg(J, k); up = sg(J, k + 1) if k + 1 in ks else None; ch = [i for i in (k - 1, k, k + 1) if i in ks and (sg(J, i) < 0).any()]; ln = lambda e: os.path.exists(f"{J}/{k}.{e}") and (os.path.exists(f"{O}/{k}.{e}") or os.link(f"{J}/{k}.{e}", f"{O}/{k}.{e}")); [ln(e) for e in ("s", "spc.npy", "sgn.npz")]
    if not ch: [ln(e) for e in ("mid.npz", "num.npz")]
    if k not in ch: [ln(e) for e in ("g", "n", "geo.npz", "rel.npy", "fib.npy")]
    if not {k, k + 1} & set(ch): ln("npz")
    else:
        z = dict(np.load(f"{J}/{k}.npz"))
        if "oa" in z: x, y = s[z["oa"]], up[z["ob"]]; g = (x == y) | (z["ok"] == 0); z["ok"] = z["ok"] * x; z.update({i: z[i][g] for i in ("oa", "ob", "ok", "oc")})
        np.savez(f"{O}/tmpt{k}.npz", **z); os.replace(f"{O}/tmpt{k}.npz", f"{O}/{k}.npz")
    if k not in ch: return f"slab {k} as it was"
    z = dict(np.load(f"{J}/{k}.geo.npz")); q = len(s); v = unit(z["v"])[0]; z["v"] = z["v"] * s[:, None]; np.savez(f"{O}/tmpt{k}.npz", **z); os.replace(f"{O}/tmpt{k}.npz", f"{O}/{k}.geo.npz"); m = s < 0
    r = np.load(f"{J}/{k}.rel.npy"); r[:q][m] = -r[:q][m][:, :, ::-1]; np.save(f"{O}/{k}.rel.npy", r)   # basis(-n): the first axis stays, the second turns round
    if os.path.exists(f"{J}/{k}.fib.npy"): r = np.load(f"{J}/{k}.fib.npy"); r[:q][m] *= -1; np.save(f"{O}/{k}.fib.npy", r)
    n, c, e, S = Q.graph(J, k); o = Q.over(e, S); o = Q.sense(e, S, o) * o; t = e["k"] - o; S1 = np.ones(max(n, q), "i4"); S1[:q] = s; x, y = S1[e["a"]], S1[e["b"]]; sp = np.load(f"{J}/{k}.spc.npy")[:q] / 8.; g = x == y; i = np.nonzero(~g & (t == 0) & (e["a"] < q) & (e["b"] < q))[0]; a, b = e["a"][i], e["b"][i]; D = z["c"][b] - z["c"][a]; h = np.maximum(abs((D * v[a]).sum(1)), abs((D * v[b]).sum(1))) / np.where(sp[a] > 0, sp[a], 9); g[i[h < .35]] = True
    e = e.copy(); e["k"] = t * x + o; W = e["w"].sum(); w = e["w"][~g].sum(); m1 = (~g).sum(); e = e[g]; open(f"{O}/{k}.g", "wb").write(b"uwv1 %d %d\n" % (n, len(e)) + c.tobytes() + e.tobytes()); return f"slab {k}: {m.sum()} patches turned; {m1} links between turned and not turned left out, {w / W:.5f} of the weight"
if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
    if AV[1] == "look":
        from PIL import Image; J = AV[2]; R = []; U = np.loadtxt("umb0.txt")
        for a in AV[4:]:
            k = int(a); z = np.load(f"{J}/{k}.geo.npz"); c = z["c"]; v, l = unit(z["v"]); z0 = 2 * np.median(c[l > 40, 0]); m = (abs(c[:, 0] - z0 / 2) < 10) & (l > 40); s = np.load(f"{J}/{k}.sgn.npz")["s"][m]; c, v = c[m], v[m]; o = sum((c[:, i] - np.interp(z0, U[:, 0], U[:, i]) / 2) * v[:, i] for i in (1, 2)); lo = np.quantile(c[:, 1:], .001, 0) - 20; sc = ((np.quantile(c[:, 1:], .999, 0) + 20 - lo) / (420, 640)).max(); i, j = np.clip((c[:, 1:] - lo) / sc, 0, (418, 638)).astype(int).T; row = []
            for d in (o, o * s, s):
                im = np.zeros((420, 640, 3), "u1"); [im.__setitem__((i + p, j + r), np.where((d > 0)[:, None], (40, 220, 90), (240, 50, 40))) for p in (0, 1) for r in (0, 1)]; row.append(im)
            R.append(np.concatenate(row, 1))
        Image.fromarray(np.concatenate(R)).save(AV[3], quality=80); raise SystemExit
    J = AV[2]; ks = sorted(map(int, AV[3 if AV[1] == "find" else 4:]))
    if AV[1] == "find":
        with ProcessPoolExecutor(max(int(os.environ.get("NP", 6)), (os.cpu_count() or 8) // 2)) as p:
            [Q.say(l) for l in p.map(find, [J] * len(ks), ks)]; print("each slab by itself:\n" + pairs(J, set(ks)), flush=True); has = {k for k in ks if "oa" in np.load(f"{J}/{k}.npz")}
            for n in range(int(os.environ.get("ROUNDS", 3))):   # then with its neighbours, every other slab at a time
                for o in (0, 1): m = ks[o::2]; l = list(p.map(find, [J] * len(m), m, [[i for i in (k - 1, k + 1) if i in ks and min(i, k) in has] for k in m]))
            print("with its neighbours:", flush=True)
    else: assert not os.path.exists(f"{J}/signs.done"), "turned already"; os.makedirs(AV[3], exist_ok=True); [Q.say(turn(J, AV[3], k, set(ks))) for k in ks]
    print(pairs(J, set(ks)) if AV[1] == "find" else "SIGNS TURNED", flush=True)
