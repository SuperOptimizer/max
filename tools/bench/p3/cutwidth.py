"""cutwidth.py J HOME K K ...: how wide is the doubt that cuts trusted pieces apart? Pieces of rollpieces.py (blocks J/K.mid.npz), joined also through at most 1, 2, 3, 5, 9 doubtful patches in a row, all links on the way along one sheet and met (a count only: no claim that such a join is right); grit left out"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J, rollpieces as R
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D, H = AV[1:3]; ks = sorted(map(int, AV[3:])); Z = [np.load(f"{D}/{k}.npz") for k in ks]; Q = [np.load(f"{D}/{k}.mid.npz") for k in ks]; at = np.r_[0, np.cumsum([len(q["mark"]) for q in Q])]; n = at[-1]; top = len(ks) - 1
ar = np.concatenate([sum(z["area"][h] for h in range(3) if (h != 0 or i == 0) and (h != 2 or i == top)) for i, z in enumerate(Z)]).astype("f8"); mk = np.concatenate([q["mark"] for q in Q]); gr = np.concatenate([R.grit(H, D, k, ks[-1]) for k in ks]) > 38; a, b = [], []
for i, k in enumerate(ks):
    q = Q[i]["ab"]; a.append(q[0] + at[i]); b.append(q[1] + at[i])
    if i < top: z = Z[i]; g = z["oc"] >= 8; m = g.sum(); y = (np.unpackbits(Q[i]["up"], count=m) & np.unpackbits(Q[i + 1]["dn"], count=m)) > 0; a.append(z["oa"][g][y] + at[i]); b.append(z["ob"][g][y] + at[i + 1])
a, b = np.concatenate(a), np.concatenate(b); t = (mk <= 1e-9) & ~gr; ok = ~gr[a] & ~gr[b]; a, b = a[ok], b[ok]; far = np.where(t, 0, 99).astype("i1")
for d in range(1, 6):   # steps from the nearest trusted patch
    x = np.zeros(n, bool); x[b[far[a] == d - 1]] = True; x[a[far[b] == d - 1]] = True; far[x & (far == 99)] = d
print("area by steps from trusted ground:", {d: round(float(ar[(far == d) & ~gr].sum())) for d in (0, 1, 2, 3, 4, 5, 99)}, "cm2")
for w in (0, 1, 2, 3, 5, 9):   # an edge lies on a way through at most far[a] + far[b] doubtful patches
    g = far[a].astype(int) + far[b] <= w; _, l = connected_components(csr_matrix((np.ones(g.sum(), "i1"), (a[g], b[g])), (n, n)), False); r = np.sort(np.bincount(l[t], ar[t]))[::-1]; tot = r.sum(); print(f"through at most {w}: trusted {tot:.0f} cm2, half in pieces of {r[np.searchsorted(np.cumsum(r), tot / 2)]:.2f} and over; of 5 cm2 and over {(r >= 5).sum()}, holding {r[r >= 5].sum() / tot:.3f}; largest {np.round(r[:5], 1)}", flush=True)
