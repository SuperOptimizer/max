"""segmask.py UM MESHDIR OUT [LABELS.zarr]: for segments that share papyrus, which nodes to leave out so that each piece of papyrus is inked once: OUT/SEGMENT.npy, true where a larger segment has the node already (overlap.py's rule; holes and specks under 5 nodes closed, 4 nodes of margin kept for context). Prints cm2 before and after."""
import os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
A = sys.argv[1:]; sys.argv = ["x", A[0], A[1], "-", "/dev/null"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import overlap as o
S = sorted(os.listdir(A[1])); M = {s: o.mesh(s) for s in S}; q = (o.UM * 1e-4) ** 2; S.sort(key=lambda s: -M[s][2].sum()); os.makedirs(A[2], exist_ok=True); done = []; tot = 0
for a in S:
    m, n, W, ok = M[a]; z = np.zeros(ok.shape, bool)
    for b in done:
        P, N = M[b][0][M[b][3]], M[b][1][M[b][3]]; d, i = cKDTree(P).query(m[ok], distance_upper_bound=24, workers=16); g = np.flatnonzero(np.isfinite(d)); h = np.zeros(ok.sum(), bool); h[g] = np.abs(((m[ok][g] - P[i[g]]) * N[i[g]]).sum(-1)) <= 8; z[ok] |= h
    k = np.ones((5, 5), bool); z = ndi.binary_opening(ndi.binary_closing(z | ~ok, k, border_value=1), k); z = ndi.binary_erosion(z, iterations=4, border_value=1) & ok; np.save(f"{A[2]}/{a}.npy", z); done.append(a); left = W[~z].sum() * q; tot += left; print(a[-9:], "%.0f cm2, to ink %.0f" % (W.sum() * q, left))
print("together %.0f" % tot)
