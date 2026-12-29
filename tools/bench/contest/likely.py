"""likely.py OUT LAY.npz J UW.n OUTDIR: which signs part right from wrong likely ground (docs/wsm.md, "Working round v3's quirks")? After fibstep.py (OUT-steps.npz: steps of 3.6 mm judged by the fibres). For each place of fibstep's lattice (48 x 48 pixels), from the patches laid in it: mark: the share of the links' weight missed (K.mid.npz), by area; own: the same with the joint count's numbers UW.n; solo, block: the share of patches whose number against the joint count's is not the place's commonest one, in the slab's own solve and in the worst block of three; space: the sheets' distance, mm; far: mm to bridged or red ground. For a step: the worse of its two ends, and jump: the solves by which its two ends are another number of turns apart than by the joint count.
mark: likely.py mark OUT OUTDIR writes OUT.sure.u8, likely ground 1 mm and more from bridged and red ground, on papyrus (scan 40 and over), in places whose steps to other such places all solves tell alike (class "sure 1": as clean as trusted on 0358), and sets it to 3 in OUT.g.u8; v3's own grades stay in OUT.g0.u8.
OUTDIR/likely.npz: S (steps x signs), slab (steps), the names. `likely.py read OUTDIR OUT K0 K1 [EXPR [NAME]] ...`: wrong steps (fibstep's fit) by each sign's classes, or for classes given as expressions of the signs, on steps with both ends in slabs K0 .. K1; g is the grade"""
import sys, os, numpy as np
AV = sys.argv; sys.path.insert(0, "max/tools/bench/p3"); PI = 48; NM = ["mark", "own", "solo", "block", "space", "far", "jump"]
if __name__ == "__main__" and AV[1] not in ("read", "mark"):
    from scipy.ndimage import distance_transform_edt as edt
    O, L, D, UN, OD = AV[1:6]; sys.argv = AV[:1]; import joinslabs as J
    os.makedirs(OD, exist_ok=True); h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; mm = Q * 2e-3 * float(os.environ.get("UM", 9.362)); R = np.load(O + "-steps.npz")["R"].astype("f8"); Z = np.load(L); ks = [int(k) for k in Z["slabs"]]; at = Z["at"]; nd = Z["node"]; lf = Z["leaf"] == 0; U = Z["U"]; nr, nc = h // PI + 2, w // PI + 2
    p = np.floor((U - [u0, v0]) / Q / PI).astype("i8"); ok = lf & (p >= 0).all(1) & (p[:, 0] < nc) & (p[:, 1] < nr); q = np.nonzero(ok)[0]; cell = p[q, 1] * nc + p[q, 0]; node = nd[q]; M = nr * nc; sl = np.searchsorted(at, node, "right") - 1; loc = node - at[sl]
    n = int(at[-1]); un = np.fromfile(UN, "i4"); assert len(un) == n; un = un[node]; ar = np.zeros(len(q), "f4"); mk, sp = ar.copy(), np.full(len(q), np.nan, "f4"); sol = np.full((len(q), 4), np.nan, "f4")   # own solve, block of the slab below, its own, above
    for i, k in enumerate(ks):
        m = sl == i; l = loc[m]; ar[m] = np.load(f"{D}/{k}.npz")["area"].sum(0)[l]; mk[m] = np.load(f"{D}/{k}.mid.npz")["mark"][l]; s = np.load(f"{D}/{k}.spc.npy"); s = np.concatenate([s, np.zeros(max(0, int(at[i + 1] - at[i]) - len(s)), s.dtype)])[l] / 8.; sp[m] = np.where(s > 0, s, np.nan); sol[m, 0] = np.fromfile(f"{D}/{k}.n", "i4")[l] - un[m]
        for j, b in enumerate((k - 1, k, k + 1)):
            if os.path.exists(f"{D}/{b}.num.npz"): z = np.load(f"{D}/{b}.num.npz"); c = list(z["slabs"]).index(k); sol[m, 1 + j] = z["num"][z["at"][c]:z["at"][c + 1]][l] - un[m]
    J.say(f"{len(q)} patches laid; own numbers of {len(ks)} slabs read"); E, S_, a_, ne = J.joined(D, ks); full = np.fromfile(UN, "i4"); bad = np.where(full[E["b"]] - full[E["a"]] == E["k"], 0, E["w"]); mi = np.bincount(E["a"], bad, n) + np.bincount(E["b"], bad, n); wt = np.bincount(E["a"], E["w"], n) + np.bincount(E["b"], E["w"], n); del E, S_, full
    ar = np.maximum(ar, 1e-6); s = lambda v, g=slice(None): np.bincount(cell[g], v, M); T = s(ar); C = {"mark": s(ar * np.minimum(mk, 1)) / np.maximum(T, 1e-9), "own": s(mi[node]) / np.maximum(s(wt[node]), 1e-9)}; g = np.isfinite(sp); C["space"] = s(ar[g] * sp[g], g) / np.maximum(s(ar[g], g), 1e-9) * 2e-3 * float(os.environ.get("UM", 9.362))
    def mode(v):   # by cell: the commonest value by area and the share of area off it
        g = np.isfinite(v); k = np.unique((cell[g] << 24) + (v[g].astype("i8") + (1 << 23)), return_inverse=True); a = np.bincount(k[1], ar[g]); c = k[0] >> 24; o = np.lexsort((a, c)); last = np.r_[c[o][1:] != c[o][:-1], True]; m = np.full(M, np.nan); r = np.full(M, np.nan); i = o[last]; m[c[i]] = (k[0][i] & (1 << 24) - 1) - (1 << 23); r[c[i]] = 1 - a[i] / np.maximum(np.bincount(cell[g], ar[g], M)[c[i]], 1e-9); return m, r
    sb = np.full(M, -1); o = np.argsort(ar, kind="stable"); sb[cell[o]] = sl[o]; mo = [mode(np.where(np.isfinite(sol[:, j]), sol[:, j], np.nan)) if j == 0 else None for j in range(1)]
    # a block's numbers have an origin of their own, so solve by solve: solve k + d for the patches of slab k
    be = sl[:, None] + np.array([0, -1, 0, 1]); MB = {}
    for j in range(len(ks)):
        for kind in ("solo", "block"):
            v = np.full(len(q), np.nan, "f4"); cols = [0] if kind == "solo" else [1, 2, 3]
            for c in cols: m = (be[:, c] == j); v[m] = sol[m, c]
            MB[kind, j] = mode(v)
    for kind in ("solo", "block"): C[kind] = np.fmax.reduce([MB[kind, j][1] for j in range(len(ks))])
    g_ = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); t_ = np.memmap(O + ".two.u8", "u1", "r", shape=(h, w)); f = 4; H, W = h // f, w // f; b_ = np.zeros((H, W), bool)
    for r in range(0, H, 64): e = min(r + 64, H); y = np.asarray(g_[r * f:e * f, :W * f]) == 1; y |= np.asarray(t_[r * f:e * f, :W * f]) > 0; b_[r:e] = y.reshape(e - r, f, W, f).any((1, 3))
    d = edt(~b_) * f * mm; far = np.full(M, 0.); yy, xx = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij"); cy, cx = np.minimum((yy * PI + PI // 2) // f, H - 1), np.minimum((xx * PI + PI // 2) // f, W - 1); C["far"] = d[cy, cx].ravel()
    ax, i, j = R[:, 0].astype(int), R[:, 1].astype(int), R[:, 2].astype(int); A = i * nc + j; B = np.where(ax == 0, i * nc + j + 1, (i + 1) * nc + j); J2 = np.zeros((2, M)); near = C["far"] >= 1; seen = np.zeros(M, int); off = np.zeros(M, int)   # J2: solves apart on the step from a place along the strip and up it
    for a_, st in ((0, 1), (1, nc)):
        both = np.zeros(M, bool); n_ = M - st
        for (kind, k), (m, r) in MB.items(): x = m[:n_] - m[st:]; f_ = np.isfinite(x); both[:n_] |= f_; J2[a_, :n_] += f_ & (x != 0)
        if a_ == 0: both[nc - 1::nc] = False
        ok_ = np.nonzero(both[:n_] & near[:n_] & near[st:])[0]; bad_ = J2[a_, ok_] > 0
        for e in (ok_, ok_ + st): seen += np.bincount(e, minlength=M); off += np.bincount(e, bad_, M).astype(int)
    jump = np.where(ax == 0, J2[0, A], J2[1, A]); C["sure"] = (near & (seen > 0) & (off == 0)).astype("f4")
    worse = lambda c, f: f(C[c][A], C[c][B]); S = np.column_stack([worse("mark", np.fmax), worse("own", np.fmax), worse("solo", np.fmax), worse("block", np.fmax), worse("space", np.fmin), worse("far", np.minimum), jump]).astype("f4"); lo, hi = np.minimum(sb[A], sb[B]), np.maximum(sb[A], sb[B]); np.savez(f"{OD}/likely.npz", S=S, slab=np.array(ks)[np.stack([lo, hi], 1)], ab=np.stack([A, B], 1), names=NM, nc=nc, **{"c_" + k: v.astype("f4") for k, v in C.items()}, c_slab=np.array(ks)[sb]); J.say("LIKELY DONE")
if __name__ == "__main__" and AV[1] == "mark":
    from scipy.ndimage import distance_transform_edt as edt
    O, OD = AV[2:4]; h, w = (int(v) for v in open(O + ".txt").read().split()[:2]); mm = float(open(O + ".txt").read().split()[4]) * 2e-3 * float(os.environ.get("UM", 9.362)); Z = np.load(f"{OD}/likely.npz"); nc = int(Z["nc"]); f = O + ".g0.u8"; os.path.exists(f) or os.system(f"cp {O}.g.u8 {f}"); g = np.fromfile(f, "u1").reshape(h, w); t = np.fromfile(O + ".two.u8", "u1").reshape(h, w) > 0; d = edt((g != 1) & ~t) * mm; m = (g == 2) & (d >= 1) & (Z["c_sure"] > 0)[np.arange(h)[:, None] // PI * nc + np.arange(w)[None] // PI]; os.path.exists(O + ".ct.u8") and np.logical_and(m, np.fromfile(O + ".ct.u8", "u1").reshape(h, w) >= 40, out=m); m.astype("u1").tofile(O + ".sure.u8"); g[m] = 3; g.tofile(O + ".g.u8.part"); os.replace(O + ".g.u8.part", O + ".g.u8"); q = mm * mm / 100; print(f"sure: {m.sum() * q:.0f} cm2 of {((g == 2) | m).sum() * q:.0f} likely; trusted {((g == 3) & ~m).sum() * q:.0f} by the mark, {(g == 3).sum() * q:.0f} now")
if __name__ == "__main__" and AV[1] == "read":
    OD, O, K0, K1 = AV[2], AV[3], int(AV[4]), int(AV[5]); ex = AV[6:]; sys.argv = [AV[0], O, "-"]; import fibstep as F
    Y = np.load(O + "-steps.npz"); R = Y["R"].astype("f8"); F.TAU = Y["noise"].astype("f8"); Z = np.load(f"{OD}/likely.npz"); S = Z["S"].astype("f8"); inn = (Z["slab"] >= K0).all(1) & (Z["slab"] <= K1).all(1); g = R[:, 3]; V = dict(zip(NM, S.T)); V["g"] = g; V["ax"] = R[:, 0]; per = PI * F.px / 10
    def say(nm, m):
        m = m & inn
        if m.sum() < 300: print(f"  {nm}: {m.sum()} steps, too few"); return
        e, s, p = F.share(R[m], 12); print(f"  {nm}: {m.sum()} steps, {(m & (g == 2)).sum() / max((inn & (g == 2)).sum(), 1):.3f} of the likely; own beats one neighbour {np.mean(F.both(R[m]) > 0):.3f}; wrong {e:.3f} +- {s:.3f}; no fibres to tell by {p[F.GR < .049].sum():.2f}", flush=True)
    print(f"slabs {K0} .. {K1}: {inn.sum()} steps"); say("trusted", g == 3); say("likely", g == 2)
    if ex: [say(e, eval(e, {"np": np}, V)) for e in ex]
    else:
        for nm, cut in (("mark", (0, 1e-9, .002, .005, .01, .02, .05, .1, 9)), ("own", (0, 1e-9, .002, .005, .01, .02, .05, .1, 9)), ("solo", (0, 1e-9, .02, .1, .3, 9)), ("block", (0, 1e-9, .02, .1, .3, 9)), ("space", (0, .11, .13, .15, .17, .2, 9)), ("far", (0, .1, 1, 2, 3, 5, 99)), ("jump", (0, 1, 2, 9))):
            print(nm); [say(f"{a:g} to {b:g}", (g == 2) & (V[nm] >= a) & (V[nm] < b)) for a, b in zip(cut[:-1], cut[1:])]
