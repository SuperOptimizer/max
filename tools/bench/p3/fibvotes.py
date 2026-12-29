"""fibvotes.py OUT LAY.npz OWN.n K0 K1 J [PITCH 3.6]: the fibres' say about the count everywhere on a strip (docs/wsm.md, "The fibres judge the count"): on a lattice of PITCH mm, along the strip (horizontal fibres) and up it (upright ones), a bundle against the one 2.4 mm on (gapfib.py), on the sheet as laid and on the sheets one turn up and down there. Only known ground whose picture still lies on its own patch (levels.py smears a step over its surroundings: read there, the vote favoured what was laid, wallvote.py's control); where the bundle 2.4 mm on has none, the next one that has, to 6 mm. OUT: with fibpat.py's patterns; OWN.n: the numbers it was laid by, slabs K0 .. K1; GAPS: OUT-gap.npz of known ground (gapfib.py holes), for the odds.
OUT-votes.npz: a, b (patches, counted over all slabs K0 .. K1), m: number of b less number of a as the fibres have it, odds: its log odds against the next best, d: 0 where that is as laid, else the turns off; ax, T, u, v: kind of fibre, count and pixel; b3, m3, la: the patch on each of the three sheets (as laid, a turn out, in; -1 none), its number less that of a if the fibres go on there, log odds of 0 over 1, 0 over 2, 1 over 2. For units.py (VOTES=file). Prints how often the fibres are with the strip, by grade"""
import sys, os, numpy as np
AV = sys.argv; O, L, OWN, K0, K1, JD = AV[1:4] + [int(AV[4]), int(AV[5]), AV[6]]; PIT = float(AV[7]) if len(AV) > 7 else 3.6; sys.argv = [AV[0], "holes", O, L, "1"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gapfib as F
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d as g1
NP = int(os.environ.get("NP", 24)); PC = 3; GG = 4; EX = int((.3 + 2.4 * np.tan(np.radians(3))) / F.FP)
def seat(v, u): return F.IX[min(v // F.ST, F.IX.shape[0] - 1), min(u // F.ST, F.IX.shape[1] - 1)]
def job(q):
    out, Lb, Rb, at = [], [], [], []
    for ax, k, m, *g_ in q:   # the near bundle's first segment, its middle across; -1: the far one lies before it; segments between, if not GG
        gg = g_[1] if len(g_) > 1 else GG; g_ = g_[0] if g_ else 1; kf = k + g_ * gg; ex = EX if gg == GG else int((.3 + (gg - 1) * F.SEG * np.tan(np.radians(3))) / F.FP); vf, uf = (m // 2, (kf * F.CS + F.CS // 2) // 2) if ax == 0 else ((kf * F.CS + F.CS // 2) // 2, m // 2); vn, un = (m // 2, (k * F.CS + F.CS // 2) // 2) if ax == 0 else ((k * F.CS + F.CS // 2) // 2, m // 2)
        if not (4 <= vf < F.h - 8 and 4 <= uf < F.w - 8 and 4 <= vn < F.h - 8 and 4 <= un < F.w - 8): continue
        j, i = seat(vf, uf), seat(vn, un)
        if j < 0 or i < 0: continue
        l = F.bundle(ax, k, m, -g_, 0)
        if l is None: continue
        p = np.asarray(F.X[vf, uf]); n_ = np.cross(F.X[vf, uf + 3] - F.X[vf, uf - 3], F.X[vf + 3, uf] - F.X[vf - 3, uf]); n_ = n_ / max(np.linalg.norm(n_), 1e-9)
        if not np.isfinite(n_).all() or not np.isfinite(p).all(): continue
        c, nd = [], []
        for d in (0, 1, -1):
            z = (vf, uf) if d == 0 else F.there(p, n_, F.T[j], d); nd.append(-1 if z is None else F.NR[seat(*z)]); c.append(None if z is None or nd[-1] < 0 else F.bundle(ax, *(((2 * z[1]) // F.CS, 2 * z[0]) if ax == 0 else ((2 * z[0]) // F.CS, 2 * z[1])), g_, ex))
        if c[0] is None or (c[1] is None and c[2] is None): continue
        r = len(out); out.append([ax, F.T[j], un, vn, F.NR[i], *nd, min(F.GP[i], F.GP[j]), np.nan, np.nan, np.nan]); [(Lb.append(F.norm(l)), Rb.append(F.norm(b)), at.append((r, 9 + g))) for g, b in enumerate(c) if b is not None]
    if not out: return np.zeros((0, 12))
    out = np.array(out, "f8")
    w_ = np.array([b.shape[1] for b in Rb])
    for e in np.unique(w_):
        i = np.nonzero(w_ == e)[0]
        for a in range(0, len(i), 48): y = i[a:a + 48]; out[tuple(np.array([at[c] for c in y]).T)] = F.paths(np.stack([Lb[c] for c in y]), np.stack([Rb[c] for c in y]), [F.PR[PC]])[:, 0]
    return out
BI = np.arange(-1.2, 1.2001, .01)
def odds(f):   # of a likeness over another one's, by kind of fibre
    gz = np.load(f)["R"]; r = []
    for ax in (0, 1): q = gz[(gz[:, 0] == ax) & (gz[:, 1] == 0)][:, 6:].reshape(-1, 5, len(F.PR))[..., PC]; z = np.r_[q[:, 0] - q[:, 1], q[:, 0] - q[:, 2]]; z = z[np.isfinite(z)]; c = g1(np.histogram(z, np.r_[BI - .005, BI[-1] + .005])[0].astype("f8"), 5) + .02; r.append(np.log(c / c[::-1]))
    return r
def lying():   # known ground whose picture lies on its own patch, and the share of a bundle's own ground that is such, for both kinds of fibre
    from scipy.ndimage import uniform_filter
    on = abs(((F.TR.data[:, :3] - Z["x"][F.NEAR]) * Z["n"][F.NEAR]).sum(1)); F.ON = (F.GP >= 2) & (on < 1.5); s_ = F.IX >= 0; kn = s_ & F.ON[F.IX]; F.FULL = [uniform_filter(kn.astype("f4"), z) for z in ((9, 5), (5, 9))]; return kn
def full(ax, k, m, sg):   # the bundle of three segments from k on in direction sg
    a = int(((k + sg) * F.CS + F.CS // 2) // 2); v, u = (m // 2, a) if ax == 0 else (a, m // 2); return 0 <= v < F.h and 0 <= u < F.w and F.FULL[ax][min(v // F.ST, F.IX.shape[0] - 1), min(u // F.ST, F.IX.shape[1] - 1)] >= .8
def ready():
    global Z
    Z = np.load(L); ST = F.ST; P = np.asarray(F.X[ST // 2::ST, ST // 2::ST]); g = np.isfinite(P[..., 0]) & (np.asarray(F.G[ST // 2::ST, ST // 2::ST]) >= 1); F.py, F.px_ = np.nonzero(g); P = P[g]; F.GP = np.asarray(F.G[ST // 2::ST, ST // 2::ST])[g]; lf = Z["leaf"] == 0; near = np.nonzero(lf)[0][cKDTree((Z["U"][lf] - [F.u0, F.v0]) / F.Q).query(np.stack([F.px_, F.py], 1) * ST + ST // 2, workers=16)[1]]; F.T = Z["T"][near].astype("f8"); F.NEAR = near; F.IX = np.full(g.shape, -1); F.IX[F.py, F.px_] = np.arange(len(P)); F.TR = cKDTree(np.c_[P, F.T * 200.])
    n = {k: os.path.getsize(f"{JD}/{k}.n") // 4 for k in range(K0, K1 + 1)}; o_ = dict(zip(range(K0, K1 + 2), np.cumsum([0] + [n[k] for k in range(K0, K1 + 1)]))); own = np.fromfile(OWN, "i4"); assert len(own) == o_[K1 + 1]; la = Z["at"]; sl = np.array([o_[int(k)] for k in Z["slabs"]]); nd = Z["node"][near]; F.NR = nd - la[np.searchsorted(la, nd, side="right") - 1] + sl[np.searchsorted(la, nd, side="right") - 1]
    return own
if __name__ == "__main__":
    own = ready(); s = PIT / F.FP; J = [(0, int(k * s // F.CS), int((m + .5) * s)) for k in range(int(F.C2 * F.CS / s)) for m in range(int(F.H2 / s))] + [(1, int(k * s // F.CS), int((m + .5) * s)) for m in range(int(F.W2 / s)) for k in range(int(F.R2 * F.CS / s))]; lying(); J = [(ax, k, m, 1, g) for ax, k, m in J if full(ax, k, m, -1) for g in [next((g for g in range(GG, 11) if full(ax, k + g, m, 1)), 0)] if g]; print(len(J), "places"); J = [J[i:i + 60] for i in range(0, len(J), 60)]
    with Pool(NP) as p: R = np.concatenate(list(p.imap_unordered(job, J, 4)))
    LR = odds(os.environ.get("GAPS", O + "-gap.npz")); lr = lambda ax, z: np.where(ax == 0, np.interp(z, BI, LR[0]), np.interp(z, BI, LR[1])); ax = R[:, 0]; s0, s1, s2 = np.nan_to_num(R[:, 9:].T, nan=-9.); q = np.stack([s0, s1, s2], 1); b = q.argmax(1); sr = np.sort(q, 1)[:, ::-1]; od = lr(ax, sr[:, 0] - np.where(sr[:, 1] < -8, np.nan, sr[:, 1])); od = np.where(np.isfinite(od), od, 0); d = np.array([0, 1, -1])[b]; a_ = R[:, 4].astype("i8"); b_ = R[np.arange(len(R)), 5 + b].astype("i8"); m = own[b_] - own[a_] - d   # the sheet it goes on in, numbered as if it lay where the strip has the other
    ow = np.r_[own, 0]; b3 = R[:, 5:8].astype("i8"); m3 = ow[b3] - own[a_][:, None] - np.array([0, 1, -1]); np.savez(O + "-votes.npz", b3=b3, m3=m3.astype("i4"), la=np.stack([lr(ax, s0 - s1), lr(ax, s0 - s2), lr(ax, s1 - s2)], 1).astype("f4"), a=a_, b=b_, m=m.astype("i4"), odds=od.astype("f4"), d=d.astype("i1"), ax=ax.astype("i1"), T=R[:, 1].astype("f4"), u=R[:, 2].astype("i4"), v=R[:, 3].astype("i4"), s=q.astype("f4"), grade=R[:, 8].astype("i1"))
    for gr, nm in ((3, "trusted"), (2, "most likely"), (1, "bridged")): k = R[:, 8] == gr; z = np.r_[(s0 - s1)[k & (s1 > -8)], (s0 - s2)[k & (s2 > -8)]]; k.any() and print(f"{nm}: {k.sum()} places, as laid beats one neighbour {np.mean(z > 0):.3f}; best of three {np.mean(d[k] == 0):.3f}; mean log odds for the best {od[k].mean():.2f}")
