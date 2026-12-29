"""markl.py set BOX NAME CUT.npz | read CUT.npz GRAPHNAME FIELD BOX...: the vote's loop mark without the count term (votemark.py's form L): set: the cut that trusts half of BOX's papyrus, from f-NAME-graph.npz. read: at that cut, the faults of f-FIELD.npz (may be another
solve than the one the links come from) a place where trusted over their mean, a box and all; blocks of 128 voxels drawn 400 times.. docs/wsm.md, "The mark without the count term" """
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from votemark import Box, Mark, faults, key, q9
np.seterr(all="ignore"); md = sys.argv[1]; rng = np.random.default_rng(15)
if md == "set":
    D, nm, out = sys.argv[2:5]; x, m = Box(D), Mark(D, nm); C = x.places(40000, rng); a = np.sort(q9(m.mark(C, x.nrm(C), "L"))); cut = a[len(a) // 2 - 1]; np.savez(out, form="L", cut=cut); print(f"set on {D} {nm}: cut {cut:.5f}, trusts {(a <= cut).mean():.3f}, no patch {(a == 9).mean():.3f}"); sys.exit()
cut = float(np.load(sys.argv[2])["cut"]); g, fld = sys.argv[3:5]; R = []; print(f"form L, cut {cut:.5f}, links of {g}, faults of {fld}")
def show(r, n):
    U = np.unique(np.concatenate([np.r_[a[0], a[2]] for a in r])); h = lambda k, m: np.bincount(np.searchsorted(U, k), m * 1., len(U)); t, ft, u, fu = (sum(h(a[j], a[j + 1] == b) for a in r) for j, b in ((0, 1), (2, 1), (0, 0), (2, 0))); f = lambda t, ft, u, fu: (ft / t) / ((ft + fu) / (t + u)); G = rng.integers(0, len(U), (400, len(U))); a, e = f(*(v.sum() for v in (t, ft, u, fu))), np.nanstd(f(*(v[G].sum(1) for v in (t, ft, u, fu))))
    print(f"  {n}: trusted {t.sum() / (t + u).sum():.3f} of the papyrus; faults a place there over the mean {a:.3f} +- {e:.3f}, with two errors {a + 2 * e:.3f}", flush=True)
for i, D in enumerate(sys.argv[5:]):
    x, m = Box(D), Mark(D, g); C = x.places(40000, rng); A = faults(D, fld)["at"].T; t, tf = (q9(m.mark(Q, x.nrm(Q), "L")) <= cut for Q in (C, A)); R.append((1000 * i + key(C), t, 1000 * i + key(A), tf)); print(f"    {os.path.basename(D)}: links missed {m.off['L']:.4f}"); show(R[-1:], os.path.basename(D))
show(R, "all")
