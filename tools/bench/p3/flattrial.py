"""flattrial.py draw MAP UMB LAY.npz J K0 K1 MESH-nodes.npz HARDGROUND.tsv SLAB DOUBT OUT.tsv: the blocks of the flattened reading's trial (docs/wsm.md, "A second reading, flattened"): windows of 12 x 6 mm, one every 6 mm along the strip, whose middle half holds papyrus that a published sheet of HARDGROUND's slab lies on and that is hard ground (grade under 3, or 5 mm or less along the strip from a wall in question). The sheets say where to read, never what.
flattrial.py make MAP UMB OUT.tsv DIR P N: every Nth block from the Pth: laid as it is, a whole and half a sheet off after the middle (flat.py)
flattrial.py join OUT.u8 BLOCK ..: blocks (files without .u8) one behind the other along x, for one call of `wsm tiles`; prints the shape
flattrial.py split TILES BLOCK ..: the tiles of each block (BLOCK-t), as flat.py and flatvote.py read them
flattrial.py digest BLOCK ..: BLOCK-E.npz from its tiles, all that flatvote.py needs of them
flattrial.py solve J OWN.n K0 K1 VOTES.npz NEW.n K K ..: the numbers once more over slabs K .. (of K0 .. K1), from OWN, with flatvote.py's votes; the second reading weighs as much across the strip as the four grids' links along it (no other weight tried)"""
import sys, os, glob, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); AV = list(sys.argv); H, W, STEP = 80, 160, 80
if AV[1] == "draw":
    sys.argv = ["x", "x"]; import flat as F; from scipy.spatial import cKDTree
    MAP, UMB, LAY, JD, K0, K1, MN, HG, SL, DB, OUT = AV[2:13]; K0, K1, SL = int(K0), int(K1), int(SL); S = F.Strip(MAP, UMB); ST = F.ST; g = S.g; q = [l.split("\t") for l in open(HG).read().splitlines()[1:]]; nm = {t[2] for t in q if int(t[1]) == SL and t[0] == "judge"}; M = np.load(MN); ids = [i for i, s in enumerate(M["names"]) if s in nm]; k = np.isin(M["sheet"], ids); z = M["z"][k]; zl = (11944 + 616 * SL) / 2; pa = np.unique(M["patch"][k][(z >= zl) & (z < zl + 372)])
    n = {k: os.path.getsize(f"{JD}/{k}.n") // 4 for k in range(K0, K1 + 1)}; o_ = dict(zip(range(K0, K1 + 1), np.cumsum([0] + list(n.values())))); Z = np.load(LAY); lf = np.nonzero(Z["leaf"] == 0)[0]; nd = Z["node"][lf]; la = Z["at"]; w = np.searchsorted(la, nd, side="right") - 1; full = nd - la[w] + np.array([o_[int(k)] for k in Z["slabs"]])[w]; lf = lf[np.isin(full, pa)]; uv = (Z["U"][lf] - [S.u0, S.v0]) / S.Q; R = np.zeros(g.shape, bool); c = np.floor(uv / ST).astype(int); ok = (c >= 0).all(1) & (c[:, 1] < g.shape[0]) & (c[:, 0] < g.shape[1]); R[c[ok, 1], c[ok, 0]] = True; R &= g
    G = np.array(S.G[ST // 2::ST, ST // 2::ST]); D = np.loadtxt(DB, skiprows=1)[:, [6, 5]]; d, _ = cKDTree(D).query(np.argwhere(R) * ST + ST / 2); hard = np.zeros_like(R); t = np.argwhere(R); y = (G[R] < 3) | (d < 5 / .0749); hard[t[y, 0], t[y, 1]] = True; A = (ST * .0749) ** 2 / 100; print(f"{len(nm)} sheets, {len(pa)} patches; on the map {R.sum() * A:.1f} cm2, hard {hard.sum() * A:.1f}")
    L = []; wq, hq = W // ST, H // ST
    for u in range(0, g.shape[1] - wq, STEP // ST):
        m = hard[:, u + wq // 4:u + 3 * wq // 4]; r = np.nonzero(m)[0]
        if len(r) < 5: continue
        v = int(np.clip(round(np.median(r) - hq / 2 + .5), 0, g.shape[0] - hq)); m = int(m[v:v + hq].sum())
        if m >= float(os.environ.get("LEAST", .1)) * (wq // 2) * hq: L.append((v * ST, u * ST, m))
    open(OUT, "w").write("\n".join(f"{i}\t{v}\t{u}\t{m}" for i, (v, u, m) in enumerate(L)) + "\n"); cov = np.zeros_like(R); [cov.__setitem__((slice(v // ST, (v + H) // ST), slice(u // ST + W // ST // 4, u // ST + 3 * W // ST // 4)), True) for v, u, _ in L]; print(f"{len(L)} blocks, {sum(m for *_, m in L)} hard places in their middles; of the hard ground covered {(cov & hard).sum() / max(hard.sum(), 1):.3f}")
elif AV[1] == "make":
    sys.argv = ["x", "x"]; import flat as F; MAP, UMB, L, D = AV[2:6]; P, N = int(AV[6]), int(AV[7]); S = F.Strip(MAP, UMB)
    for i, v, u, _ in [tuple(map(int, l.split("\t"))) for l in open(L).read().splitlines()][P::N]:
        sg = 1 if i % 2 else -1; f = f"{D}/c{i}"
        while len(glob.glob(D + "/c*.u8")) >= int(os.environ.get("AHEAD", 1000)): time.sleep(3)   # as many wait for the net
        if not os.path.exists(f + ".npz"): print(i, F.make(S, f, v, u, H, W, ((0., 0., 0.), (sg, .45, .55), (sg * .5, .45, .55))), flush=True)
elif AV[1] == "digest":   # a block's tiles to what flatvote.py needs of them
    sys.argv = ["x", "x"]; import flat as F
    for f in AV[2:]: E, C, J = F.counts(f, f + "-t"); np.savez_compressed(f + "-E.npz", E=E, C=C, J=J); print(os.path.basename(f), "clear", round(float((C > .5).mean()), 3), flush=True)
elif AV[1] == "join":
    B = AV[3:]; Z, Y, X = map(int, np.load(B[0] + ".npz")["shape"]); V = np.memmap(AV[2], "u1", "w+", shape=(Z, Y, X * len(B)))
    for i, b in enumerate(B): V[:, :, i * X:i * X + X] = np.fromfile(b + ".u8", "u1").reshape(Z, Y, X)
    V.flush(); print(Z, Y, X * len(B))
elif AV[1] == "split":
    T, B = AV[2], AV[3:]; X = int(np.load(B[0] + ".npz")["shape"][2]); out = [[] for _ in B]; [os.makedirs(b + "-t", exist_ok=True) for b in B]
    for l in (l.split() for t in sorted(glob.glob(T + "/tiles*.tsv")) for l in open(t) if l[0].isdigit()):
        x = int(l[6]); b = x // X; e = f"/t{int(l[0]):07d}.bin"
        if (x + 191) // X == b and os.path.exists(T + e): os.replace(T + e, B[b] + "-t" + e); out[b].append("\t".join(l[:6] + [str(x - b * X)]))
    [open(b + "-t/tiles.tsv", "w").write("\n".join(o) + "\n") for b, o in zip(B, out)]; print("tiles a block", sorted({len(o) for o in out}))
else:
    JD, OWN, K0, K1, VT, NEW = AV[2:8]; ks = sorted(map(int, AV[8:])); K0, K1 = int(K0), int(K1); sys.argv = ["units.py", "x"]; import units as U; n = [os.path.getsize(f"{JD}/{k}.n") // 4 for k in range(K0, K1 + 1)]; o_ = np.r_[0, np.cumsum(n)]; all_ = np.fromfile(OWN, "i4"); assert len(all_) == o_[-1]; lo, hi = o_[ks[0] - K0], o_[ks[-1] - K0 + 1]; own = all_[lo:hi]; ref, unit, at, V, nu = U.build(JD, ks); o = np.zeros(nu, "i8"); o[unit] = own - ref; assert (o[unit] == own - ref).all(); n_, _, e, _ = U.J.graph(JD, ks[len(ks) // 2]); s1 = e["w"][e["k"] == 0].sum() / (2 * n_)   # links along the sheet on one of a patch's four sides
    f = np.load(VT); a, b, m = f["a"] - lo, f["b"] - lo, f["m"]; g = (a >= 0) & (b >= 0) & (a < hi - lo) & (b < hi - lo); a, b, m = a[g], b[g], m[g]; w = s1 * (H * .0749 / .2425) * 7 / (.12 * 40000) / 2   # patches up a block, 7 sheets, share of flatvote.py's 40,000 draws that crosses a given place, blocks that overlap by half
    r = m - (ref[b] - ref[a]); a, b = unit[a].astype("i8"), unit[b].astype("i8"); g = a != b; F = U.merge(a[g], b[g], r[g].astype("i4"), np.full(g.sum(), w)); WL = V[3].sum(); U.say(f"a side of a patch {s1:.1f}, a vote {w:.3f}; {g.sum()} votes between units, weight {F[3].sum() / WL:.4f} of the links'; missed as laid {U.cost(o, F) / F[3].sum():.4f}"); X = U.merge(*[np.concatenate([p, q]) for p, q in zip(V, F)]); c = U.cost(o, V); N = U.solve(X, nu, o.copy()); base = U.solve(V, nu, o.copy()); d = (N - o)[unit]; d -= int(np.median(d)); d0 = (base - o)[unit]; d0 -= int(np.median(d0)); U.say(f"links missed {U.cost(N, V) / WL:.5f} for {c / WL:.5f}, votes {U.cost(N, F) / F[3].sum():.4f}; {np.mean(d != 0):.5f} of the patches moved, {np.mean(d0 != 0):.5f} by solving again without the votes")
    x = all_.copy(); x[lo:hi] = own + d; x.astype("i4").tofile(NEW); x[lo:hi] = own + d0; x.astype("i4").tofile(NEW + "0")
