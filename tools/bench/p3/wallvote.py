"""wallvote.py OUT LAY.npz OWN.n K0 K1 J [PART.n K0 K1 ..]: where other solves (PART.n: numbers of slabs K0 .. K1, say three slabs alone) disagree with the numbers a strip was laid by (OWN.n), let the bundles of fibres on both sides of the walls between vote (docs/wsm.md, "The fibres judge the count"). OUT: the strip with fibpat.py's patterns; OUT-gap.npz from gapfib.py holes on known ground, or GAPS=file. TURNS=even or odd: only those speak. BIG: least size of a block (1700 patches). Patches numbered -2^31 in PART are left out.
A block: patches on which PART differs from OWN by one and the same number other than on most of the part, tied to each other along the sheet or lying on each other, turn on turn. Its walls: every place where, going along the strip or up it, known ground of the block and known ground with another difference follow each other at 5 mm and less, whether links tie them or not; known ground only where the picture still lies on its own patch (levels.py smears a step over its surroundings) (the first version took only walls with links that agree with OWN: that finds for whoever laid the strip). There one bundle outside, one inside: likeness as laid (0), on the sheet PART asks for, and on the one the other way.
Log odds of a bundle: from the holes' own scores; summed over the walls, over the spread that whole turns by 7 cm add (their lots are not independent). Verdict: confirmed: 3 and over for the present count; against: -3 and under; else silent; few: under 20 bundles. ctl.sh (blocks put a turn off by hand) says how far it can be trusted. Prints a list; OUT-wallvote.tsv, OUT-wallvote.npz (each block's patches, counted over slabs K0 .. K1, the number asked for, the summed log odds), OUT-walls.npz (each wall place read: solve, block's rank, patches a outside and b inside on the three sheets as fibvotes.py has them, own difference, log odds, count, place)"""
import sys, os, numpy as np
AV = list(sys.argv); O, L, OWN, K0, K1, JD = AV[1:4] + [int(AV[4]), int(AV[5]), AV[6]]; PARTS = [(AV[i], int(AV[i + 1]), int(AV[i + 2])) for i in range(7, len(AV), 3)]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = AV[:7]; import fibvotes as V
from multiprocessing import Pool
from scipy.ndimage import uniform_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
F = V.F; NP = int(os.environ.get("NP", 24)); PAR = {"": lambda T: T > -1, "even": lambda T: np.floor(T) % 2 == 0, "odd": lambda T: np.floor(T) % 2 == 1}[os.environ.get("TURNS", "")]; GAP = 8; BIG = int(os.environ.get("BIG", 1700))   # GAP: grid pixels of .6 mm between the two sides; BIG: patches, about a cm2
def job(q):   # places: axis, near segment, segments on to the far one, fine pixel across, direction, turns to the sheet asked for
    out = []; Lb, Rb, at = [], [], []
    for e, (ax, k, gg, m, s, dl) in q:
        kf = k + s * gg; vf, uf = (m // 2, (kf * F.CS + F.CS // 2) // 2) if ax == 0 else ((kf * F.CS + F.CS // 2) // 2, m // 2)
        if not (4 <= vf < F.h - 8 and 4 <= uf < F.w - 8): continue
        j = V.seat(vf, uf); l = F.bundle(ax, k, m, -s, 0) if j >= 0 else None
        if l is None: continue
        p = np.asarray(F.X[vf, uf]); n_ = np.cross(F.X[vf, uf + 3] - F.X[vf, uf - 3], F.X[vf + 3, uf] - F.X[vf - 3, uf]); n_ = n_ / max(np.linalg.norm(n_), 1e-9)
        if not np.isfinite(n_).all() or not np.isfinite(p).all(): continue
        ex = int((.3 + (gg - 1) * F.SEG * np.tan(np.radians(3))) / F.FP); c = []; nb = -1
        for d in (0, dl, -dl):
            z = (vf, uf) if d == 0 else F.there(p, n_, F.T[j], d); nb = F.NR[V.seat(*z)] if d == dl and z is not None else nb; c.append(None if z is None else F.bundle(ax, *(((2 * z[1]) // F.CS, 2 * z[0]) if ax == 0 else ((2 * z[0]) // F.CS, 2 * z[1])), s, ex))
        if c[0] is None or c[1] is None: continue
        r = len(out); out.append([e, ax, F.T[j], (uf if ax else vf), np.nan, np.nan, np.nan, F.NR[V.seat(*((m // 2, (k * F.CS + F.CS // 2) // 2) if ax == 0 else ((k * F.CS + F.CS // 2) // 2, m // 2)))], F.NR[j], nb, dl, *p, uf, vf]); [(Lb.append(F.norm(l)), Rb.append(F.norm(b)), at.append((r, 4 + g))) for g, b in enumerate(c) if b is not None]
    if not out: return np.zeros((0, 16))
    out = np.array(out, "f8"); w_ = np.array([b.shape[1] for b in Rb])
    for e in np.unique(w_):
        i = np.nonzero(w_ == e)[0]
        for a in range(0, len(i), 48): y = i[a:a + 48]; out[tuple(np.array([at[c] for c in y]).T)] = F.paths(np.stack([Lb[c] for c in y]), np.stack([Rb[c] for c in y]), [F.PR[V.PC]])[:, 0]
    return out
def walls(D, R, kn, fl):   # grids of difference, block, known -> places, block of each
    J, B = [], []; C = F.CS / 2; S = F.ST
    for ax in (0, 1):
        d, r, k, fu = (D, R, kn, fl[0]) if ax == 0 else (D.T, R.T, kn.T, fl[1].T)
        for v in range(4, len(k) - 4, 4):   # each 2.4 mm across
            u = np.nonzero(k[v])[0]; a, b = u[:-1], u[1:]; q = (b - a <= GAP) & (abs(d[v, a] - d[v, b]) == 1); a, b = a[q], b[q]
            for x, y in zip(a, b):
                if x < 3 or y + 3 >= k.shape[1] or fu[v, x - 2] < .8 or fu[v, y + 2] < .8 or r[v, x - 2] != r[v, x] or r[v, y + 2] != r[v, y] or d[v, x - 2] != d[v, x] or d[v, y + 2] != d[v, y]: continue
                k0, k1 = int(((x + 1) * S - C / 2) // C) - 1, int((y * S + C / 2) // C) + 1; k0, k1 = (k0, max(k1, k0 + V.GG)); m = 2 * (v * S + S // 2)
                if r[v, y] > 0: J.append((ax, k0, k1 - k0, m, 1, -int(d[v, y] - d[v, x]))); B.append(r[v, y])
                if r[v, x] > 0: J.append((ax, k1, k1 - k0, m, -1, -int(d[v, x] - d[v, y]))); B.append(r[v, x])
    return J, np.array(B, "i8")
if __name__ == "__main__":
    own = V.ready(); Z = np.load(L); LR = V.odds(os.environ.get("GAPS", O + "-gap.npz")); lf = Z["leaf"] == 0; nd = Z["node"]; la = Z["at"]; sl = [int(k) for k in Z["slabs"]]; wh = np.searchsorted(la, nd, side="right") - 1; a, b = Z["a"], Z["b"]; x = Z["x"]; T = Z["T"]
    n = {k: os.path.getsize(f"{JD}/{k}.n") // 4 for k in range(K0, K1 + 1)}; first = lambda a, b: dict(zip(range(a, b + 2), np.cumsum([0] + [n[k] for k in range(a, b + 1)]))); o_ = first(K0, K1); from scipy.spatial import cKDTree
    near = np.nonzero(lf)[0][cKDTree((Z["U"][lf] - [F.u0, F.v0]) / F.Q).query(np.stack([F.px_, F.py], 1) * F.ST + F.ST // 2, workers=16)[1]]; on = abs(((F.TR.data[:, :3] - x[near]) * Z['n'][near]).sum(1)); known = (F.GP >= 2) & (on < 1.5); print(f'known ground {np.mean(F.GP >= 2):.3f} of the strip\'s, lying on its patch {np.mean(known):.3f}'); D = np.empty(len(nd), "i4"); out = []; keep = []; pl = []; full = nd - la[wh] + np.array([o_[s] for s in sl])[wh]; print("part\tblock cm2\tturns\tslabs\tnumber asked for\tplaces\tbundles\tas laid beats asked\tas laid beats the other way\tlog odds\tspread by lots\tverdict\tmiddle z y x (cells)")
    for f, p0, p1 in PARTS:
        pn = np.fromfile(f, "i4"); q_ = first(p0, p1); assert q_[p1 + 1] == len(pn); D[:] = -99
        for i, s in enumerate(sl):
            if p0 <= s <= p1: m = wh == i; v = pn[nd[m] - la[i] + q_[s]]; D[m] = np.where(v == -2 ** 31, -99, v - own[nd[m] - la[i] + o_[s]])
        ok = lf & (D > -99); v, c = np.unique(D[ok], return_counts=True); D[ok] -= v[c.argmax()]; e = ok[a] & ok[b] & (D[a] == D[b]); _, lab = connected_components(csr_matrix((np.ones(e.sum(), "u1"), (a[e], b[e])), (len(nd), len(nd))), False); dn, rg = D[near], lab[near]; i = np.nonzero(known & (dn != 0) & (dn > -99))[0]
        d_, t = F.TR.query(np.c_[F.TR.data[i, :3], (F.T[i] + 1) * 200.], workers=16); q = (d_ < 30) & (abs(F.T[t] - F.T[i] - 1) < .1) & (dn[t] == dn[i]) & known[t]; pr, c = np.unique(np.stack([rg[i[q]], rg[t[q]]], 1), axis=0, return_counts=True); pr = pr[c >= 5]; _, bl = connected_components(csr_matrix((np.ones(len(pr), "u1"), (pr[:, 0], pr[:, 1])), (lab.max() + 1,) * 2), False); bl = bl + 1
        blk = bl[lab]; ok2 = ok & (D != 0); sz = np.bincount(blk[ok2], minlength=bl.max() + 1); big = sz >= BIG; s_ = F.IX >= 0; DG = np.where(s_, dn[F.IX], -99); RG = np.where(s_ & (DG != 0) & (DG > -99), blk[near][F.IX], 0); RG = np.where((RG > 0) & big[RG], RG, 0); kn = s_ & known[F.IX] & (DG > -99); fl = [uniform_filter(kn.astype('f4'), z) for z in ((9, 5), (5, 9))]; J, B = walls(DG, RG, kn, fl); J = list(enumerate(J))
        with Pool(NP) as p: R = np.concatenate(p.map(job, [J[y:y + 40] for y in range(0, len(J), 40)], 1))
        z = R[:, 4] - R[:, 5]; lo = np.where(R[:, 1] == 0, np.interp(z, V.BI, LR[0]), np.interp(z, V.BI, LR[1])); Bk = B[R[:, 0].astype("i8")]; lot = np.unique(np.floor(R[:, 2]) * 1e5 + R[:, 3] // 934 + R[:, 1] * 5e4, return_inverse=True)[1]
        rk = {int(r): i for i, r in enumerate(np.argsort(-sz)[:min(400, int(big.sum()))])}; pl.append(np.c_[np.full(len(R), len(pl)), [rk.get(int(q), -1) for q in Bk], lo, R])
        for r in np.argsort(-sz)[:min(400, int(big.sum()))]:
            k = (Bk == r) & PAR(R[:, 2]); m = ok2 & (blk == r); hd = f"{os.path.basename(f)}\t{sz[r] / 1700:.1f}\t{np.percentile(T[m], 2):.0f}-{np.percentile(T[m], 98):.0f}\t{sl[wh[m].min()]}..{sl[wh[m].max()]}\t{int(D[m][0]):+d}\t{(B == r).sum()}"; mid = np.median(x[m], 0).round(0).astype(int).tolist(); keep.append([full[m], int(D[m][0]), 0., int(k.sum()), 1.])
            if k.sum() < 20: out.append((sz[r], hd + f"\t{k.sum()}\t\t\t\t\tfew\t{mid}")); print(out[-1][1], flush=True); continue
            c = lo[k] - lo[k].mean(); inf = max((np.bincount(np.unique(lot[k], return_inverse=True)[1], c) ** 2).sum() / max((c ** 2).sum(), 1e-9), 1); s = lo[k].sum() / inf; o3 = R[k, 6]; q = np.isfinite(o3); keep[-1][2:] = [lo[k].sum(), int(k.sum()), inf]; vd = "confirmed" if s >= 3 else "against" if s <= -3 else "silent"; out.append((sz[r], hd + f"\t{k.sum()}\t{np.mean(z[k] > 0):.3f}\t{np.mean(R[k, 4][q] > o3[q]) if q.any() else np.nan:.3f}\t{s:+.1f}\t{inf:.2f}\t{vd}\t{mid}")); print(out[-1][1], flush=True)
    open(O + "-wallvote.tsv", "w").write("\n".join(q[1] for q in out) + "\n")
    np.savez(O + "-walls.npz", R=np.concatenate(pl), own=own)   # part, block, log odds, place, ax, T, across, s0, s asked, s other, a, b, b asked, dl, z y x, u, v
    np.savez(O + "-wallvote.npz", node=np.concatenate([q[0] for q in keep]), at=np.cumsum([0] + [len(q[0]) for q in keep]), D=np.array([q[1] for q in keep]), odds=np.array([q[2] for q in keep]), n=np.array([q[3] for q in keep]), inf=np.array([q[4] for q in keep]))
    W = np.concatenate(pl); W = W[W[:, 1] >= 0]; z = W[:, 7] - W[:, 8]; q = np.isfinite(W[:, 9]); print(f"all walls of these blocks: {len(W)} bundles, as laid beats asked {np.mean(z > 0):.3f}, as laid beats the other way {np.mean((W[:, 7] > W[:, 9])[q]):.3f}, log odds {W[:, 2].sum():+.0f}")
    for v in ("confirmed", "against", "silent", "few"): print(v, sum(f"\t{v}\t" in q[1] for q in out), f"blocks, {sum(q[0] for q in out if chr(9) + v + chr(9) in q[1]) / 1700:.0f} cm2")
