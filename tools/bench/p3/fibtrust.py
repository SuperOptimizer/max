"""fibtrust.py OUT LAY.npz J NUM.n MESH-nodes.npz K0 K1: which "most likely" ground can be called as good as trusted, by a second witness, the fibres (docs/wsm.md, "Likely ground confirmed by a second witness"; the rule and its numbers are there). OUT: the strip with fibstep.py's OUT-steps.npz; MESH: meshcheck.py's nodes of the published sheets.
Pieces: in each slab, patches in one cube of 256 cells hung together by met links. The fibres' log odds of the steps between two pieces, as laid against a turn up and a turn down, summed; the smaller sum counts. A piece is confirmed if it has at least two borders of three and more steps, all of them at C and over, and nothing against it inside.
Even turns speak, odd turns and the published sheets judge: C on slabs 0 - 2, then once on the others (READ=C). Without READ only slabs 0 - 2 are read. ALL=C: all turns speak, nothing is judged: OUT.conf.u8 (1: likely ground confirmed), the area by grade"""
import sys, os, numpy as np
AV = sys.argv; sys.argv = AV[:3]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fibstep as F
sys.argv = sys.argv[:1]
import joinslabs as J
from multiprocessing import Pool
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
O, LAY, D, NUM, MESH = AV[1:6]; K = list(range(int(AV[6]), int(AV[7]) + 1)); CUBE, NEAR, LEAST, CS = 256, 1.5, 3, (2, 4, 6, 8, 12); NP = int(os.environ.get("NP", 14)); h, w, Q, PI = F.h, F.w, F.Q, F.PI; say = J.say
Z0, Z1, CM = 11944, 11944 + 2 * 616 + 744, 1068   # slabs 0 - 2 in voxels; a centimetre
SZ = [os.path.getsize(f"{D}/{k}.n") // 4 for k in K]; AT = np.r_[0, np.cumsum(SZ)]
def clumps(i):   # of one slab: a number for each patch (its lowest member)
    k = K[i]; n, _, e, _ = J.graph(D, k); c = np.fromfile(NUM, "i4", n, offset=4 * int(AT[i])); x = np.zeros((n, 3), "f4"); q = np.load(f"{D}/{k}.geo.npz")["c"]; x[:len(q)] = q; q = (x // CUBE).astype("i8"); q = (q[:, 0] * 4096 + q[:, 1]) * 4096 + q[:, 2]; a, b = e["a"], e["b"]; g = (c[b] - c[a] == e["k"]) & (q[a] == q[b]); a, b = a[g], b[g]; _, l = connected_components(csr_matrix((np.ones(len(a), "i1"), (a, b)), (n, n)), False); f = np.full(l.max() + 1, n); np.minimum.at(f, l, np.arange(n)); return (f[l] + AT[i]).astype("i4"), np.load(f"{D}/{k}.mid.npz")["mark"] <= 1e-9
def fitb(H, U, D_, N):   # fibstep.fit on counts of binned z
    P_ = np.ones(U.shape[1]) / U.shape[1]; e = .1; n = H.sum()
    for _ in range(300): a = (1 - e) * U * P_; b = e / 2 * D_ * P_; c = e / 2 * N; s = a.sum(1) + b.sum(1) + c; r = H / s; e = float((r * (b.sum(1) + c)).sum() / n); P_ = ((a + b) * r[:, None]).sum(0); P_ /= P_.sum()
    return e
if __name__ == "__main__":
    S = np.load(O + "-steps.npz"); R = S["R"].astype("f8"); noise = S["noise"].astype("f8"); Pa = S["P"]; f = F.dens(noise); lr = lambda z: np.log((f(z[:, None] - F.GR) @ Pa) / (f(z[:, None] + F.GR) @ Pa))   # over 0: as laid (fibstep.py's walls count the other way)
    Z = np.load(LAY); lf = np.nonzero(Z["leaf"] == 0)[0]; at = Z["at"]; assert [int(k) for k in Z["slabs"]] == K; nd = Z["node"][lf]; nr, nc = (h - PI) // PI + 1, (w - PI) // PI + 1; i, j = (q.ravel() for q in np.mgrid[:nr, :nc]); v, u = PI // 2 + i * PI, PI // 2 + j * PI; d, t = cKDTree((Z["U"][lf] - [F.u0, F.v0]) / Q).query(np.stack([u, v], 1), workers=NP, distance_upper_bound=12); t = np.minimum(t, len(lf) - 1); P = np.asarray(F.X[v, u]); own = np.isfinite(d) & np.isfinite(P[:, 0]) & (abs(((P - Z["x"][lf][t]) * Z["n"][lf][t]).sum(1)) <= NEAR); T = Z["T"][lf][t]; z = P[:, 0] * 2
    gm = np.asarray([[(q == k).mean() for k in (1, 2, 3)] for q in (F.G[max(a - 20, 0):a + 20, max(b - 20, 0):b + 20] for a, b in zip(v, u))]); G2 = np.asarray([(F.G[a - PI // 2:a + PI // 2, b - PI // 2:b + PI // 2] == 2).sum() for a, b in zip(v, u)]) * (Q * J.C) ** 2; pg = np.where(gm[:, 0] > .4, 1, np.where(gm[:, 2] > .8, 3, 2)); pg[~np.isfinite(P[:, 0])] = 0; say(f"{len(pg)} places of 3.6 mm: trusted {np.mean(pg == 3):.3f}, likely {np.mean(pg == 2):.3f}, on their own patch {own[pg > 1].mean():.3f}")
    with Pool(NP) as p: q = p.map(clumps, range(len(K)), 1)
    cl, mk = (np.concatenate(v_) for v_ in zip(*q)); pc = cl[nd[t]]; say(f"{len(np.unique(pc[pg > 1]))} pieces under the places")
    ax = R[:, 0].astype(int); ia = (R[:, 1] * nc + R[:, 2]).astype("i8"); ib = np.where(ax == 0, ia + 1, ia + nc); L = np.stack([np.where(np.isfinite(R[:, c]), lr(np.nan_to_num(R[:, 6] - R[:, c])), np.nan) for c in (7, 8)], 1); fit_ = own[ia] & own[ib] & (R[:, 3] >= 2); odd = np.floor(R[:, 4]).astype(int) % 2 == 1; say(f"{len(R)} steps, {fit_.mean():.3f} of them on known ground with both ends on their own patch")
    def confirmed(use, C):   # steps that speak -> confirmed and refused pieces
        k = np.nonzero(use)[0]; a, b = pc[ia[k]], pc[ib[k]]; a, b = np.minimum(a, b), np.maximum(a, b); u_, g = np.unique(a.astype("i8") << 32 | b, return_inverse=True); ok = np.isfinite(L[k]); n = np.stack([np.bincount(g, ok[:, s], len(u_)) for s in (0, 1)], 1); s_ = np.stack([np.bincount(g, np.nan_to_num(L[k, s]), len(u_)) for s in (0, 1)], 1); A, B = u_ >> 32, u_ & 0xffffffff; inn = A == B; E = s_.min(1); bad = np.unique(A[inn & (E < 0)]); rd = ~inn & (n.min(1) >= LEAST); hi = E >= C; pcs, m = np.unique(np.r_[A[rd], B[rd]], return_counts=True); lo = np.unique(np.r_[A[rd & ~hi], B[rd & ~hi]]); r_ = pcs[m >= 2]; c_ = r_[~np.isin(r_, lo) & ~np.isin(r_, bad)]; return c_, np.setdiff1d(r_, c_)
    BI = np.arange(-1.6, 1.60001, .0025); f1 = f(BI[:, None] - F.GR[None]), f(BI[:, None] + F.GR[None]), f(BI)
    def share(cls, B=100, seed=0):   # of each class of steps: share wrong, and drawn anew by lots of one turn and 7 cm, the same lots for all
        lot = np.unique(np.floor(R[:, 4]) * 1e4 + R[:, 2] // 20, return_inverse=True)[1]; rng = np.random.default_rng(seed); W = [np.ones(lot.max() + 1)] + [np.bincount(rng.integers(0, lot.max() + 1, lot.max() + 1), minlength=lot.max() + 1).astype("f8") for _ in range(B)]; o = []
        for k in cls: zz = R[k, 6:7] - R[k, 7:9]; g = np.isfinite(zz); bi = np.clip(np.rint((zz[g] + 1.6) / .0025).astype(int), 0, len(BI) - 1); ll = np.repeat(lot[k][:, None], 2, 1)[g]; o.append([fitb(np.bincount(bi, W_[ll], len(BI)), *f1) for W_ in W])
        return np.array(o)
    if "ALL" in os.environ:
        C = float(os.environ["ALL"]); c_, r_ = confirmed(fit_, C); m = np.isin(pc, c_) & (pg == 2); M = np.memmap(O + ".conf.u8", "u1", "w+", shape=(h, w))
        for a, b in zip(v[m], u[m]): M[a - PI // 2:a + PI // 2, b - PI // 2:b + PI // 2] = np.asarray(F.G[a - PI // 2:a + PI // 2, b - PI // 2:b + PI // 2]) == 2
        M.flush(); say(f"all turns, C {C:g}: confirmed {G2[m].sum():.0f} of {G2.sum():.0f} cm2 likely ground; refused though readable {G2[np.isin(pc, r_) & (pg == 2)].sum():.0f}"); sys.exit()
    me = np.load(MESH); sh, row, col, pt, off = (me[q] for q in ("sheet", "row", "col", "patch", "off")); names = me["names"]; TH = int(me["thin"]); keep = np.array([("g137-s137" not in str(s)) for s in names])[sh]; sh, row, col, pt, off = (q[keep] for q in (sh, row, col, pt, off)); key = lambda s, r, c: (s.astype("i8") << 40) + (r.astype("i8") // TH << 20) + c // TH; ky = key(sh, row, col); o = np.argsort(ky); ky, sh, row, col, pt, off = (q[o] for q in (ky, sh, row, col, pt, off)); ST = 75 // TH * TH; pa, pb = [], []
    for dr, dc in ((ST, 0), (0, ST)): q = key(sh, row + dr, col + dc); e = np.minimum(np.searchsorted(ky, q), len(ky) - 1); g = ky[e] == q; pa.append(np.nonzero(g)[0]); pb.append(e[g])
    pa, pb = np.concatenate(pa), np.concatenate(pb); mz = me["z"][keep][o] * 2; say(f"{len(pa)} pairs of nodes 3.6 mm apart on {len(np.unique(sh))} published sheets")
    def sheets(cls, zone, B=400):   # cls: 3 trusted, 2 confirmed, 1 refused, 0 neither, of each patch -> share of pairs whose turn changes, by class, and drawn anew by sheets
        a, b = cls[pt[pa]], cls[pt[pb]]; g = zone(mz[pa]) & zone(mz[pb]); wr = off[pa] != off[pb]; ks = [g & (a == 3) & (b == 3), g & (a >= 2) & (b >= 2) & ((a == 2) | (b == 2)), g & ((a == 1) | (b == 1)) & (a > 0) & (b > 0)]; ns = len(names); N_ = np.stack([np.bincount(sh[pa[k]], minlength=ns) for k in ks]).astype("f8"); W_ = np.stack([np.bincount(sh[pa[k]], wr[k], ns) for k in ks]); rng = np.random.default_rng(1); hs = np.nonzero(N_.sum(0))[0]; dr = [np.ones(ns)] + [np.bincount(rng.choice(hs, len(hs)), minlength=ns) for _ in range(B)]; return np.array([(W_ @ q) / np.maximum(N_ @ q, 1) for q in dr]).T, N_.sum(1)
    def read(C, nm, zone):
        zs = zone(z[ia]) & zone(z[ib]); c_, r_ = confirmed(fit_ & ~odd & zs, C); st = np.zeros(len(pc), int); st[np.isin(pc, r_)] = 1; st[np.isin(pc, c_)] = 2; st[pg == 3] = 3; st[pg < 2] = 0; a, b = st[ia], st[ib]; ju = zs & odd & fit_; g2 = R[:, 3] == 2; ks = [ju & (R[:, 3] == 3), ju & g2 & (a >= 2) & (b >= 2) & ((a == 2) | (b == 2)), ju & g2 & ((a == 1) | (b == 1)) & (a > 0) & (b > 0)]; m = zone(z) & (pg == 2); say(f"{nm}, C {C:g}: confirmed {G2[m & (st == 2)].sum():.0f}, refused {G2[m & (st == 1)].sum():.0f} of {G2[m].sum():.0f} cm2 likely; steps of the odd turns: trusted {ks[0].sum()}, confirmed {ks[1].sum()}, refused {ks[2].sum()}")
        if min(k.sum() for k in ks) < 300: say("  too few steps"); return False
        s = share(ks); er = s[:, 1:].std(1); dl = s[1] - s[0]; up = dl[0] + 2 * dl[1:].std(); d3 = s[2] - s[1]; ok1 = up <= .005; ok3 = d3[0] > 2 * d3[1:].std(); cls = np.zeros(len(cl), "i1"); cls[np.isin(cl, r_)] = 1; cls[np.isin(cl, c_)] = 2; cls[mk] = 3; q, n = sheets(cls, zone); eq = q[:, 1:].std(1); ds = q[1] - q[0]; us = ds[0] + 2 * ds[1:].std(); ok2 = us <= .02
        say("  fibres of the odd turns, wrong a step: " + ", ".join(f"{t_} {s[i_, 0]:.4f} +- {er[i_]:.4f}" for i_, t_ in enumerate(("trusted", "confirmed", "refused"))) + f"; confirmed less trusted {dl[0]:+.4f}, upper end {up:+.4f}: {'holds' if ok1 else 'fails'}; refused less confirmed {d3[0]:+.4f} +- {d3[1:].std():.4f}: {'holds' if ok3 else 'fails'}")
        say("  published sheets, pairs that change turn: " + ", ".join(f"{t_} {q[i_, 0]:.4f} +- {eq[i_]:.4f} of {n[i_]:.0f}" for i_, t_ in enumerate(("trusted", "confirmed", "refused"))) + f"; confirmed less trusted {ds[0]:+.4f}, upper end {us:+.4f}: {'holds' if ok2 else 'fails'}"); return ok1 and ok2 and ok3
    mid = lambda q: (q >= Z0) & (q <= Z1); far = lambda q: (q < Z0 - CM) | (q > Z1 + CM)
    if "READ" in os.environ: say("passes" if read(float(os.environ["READ"]), "the other slabs", far) else "fails"); sys.exit()
    for C in CS:
        if read(C, "slabs 0 - 2", mid): say(f"smallest C that passes: {C}"); break
    else: say("no C passes: stop")
