"""follow.py BOX,BOX... BASE ARM...: how far a sheet is followed one way before the number steps or the surface is lost: the median of faults.py's walks (Kaplan-Meier: a walk that leaves the box or meets a tear counts as unfinished), mm, and the share followed 5 mm; walks from places with a surface. Errors: blocks of 128 voxels, drawn 400 times, paired. docs/wsm.md, "Walls and lines" """
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from votemark import faults
BX = sys.argv[1].split(","); A = sys.argv[2:]; R = {}
for a in A:
    q = [faults(D, a) for D in BX]; R[a] = (np.concatenate([z["run"] for z in q]), np.concatenate([np.isin(z["end"], ["gap", "jump", "dislocation"]) for z in q]), np.concatenate([10000 * i + (lambda k: k[:, 0] * 100 + k[:, 1] * 10 + k[:, 2])((z["start"] // 128).astype(int)) for i, z in enumerate(q)]))
U = np.unique(np.concatenate([r[2] for r in R.values()])); G = np.random.default_rng(3).integers(0, len(U), (400, len(U))); G = np.stack([np.bincount(g, None, len(U)) for g in G])
def km(r, w):
    o = np.argsort(r[0]); t, b, w = r[0][o], r[1][o], w[o]; T, i = np.unique(t, return_index=True); d = np.add.reduceat(b * w, i); n = np.cumsum(w[::-1])[::-1][i]; s = np.cumprod(1 - d / np.maximum(n, 1e-9)); k = np.nonzero(s < .5)[0]
    if not len(k): return T[-1], s[np.searchsorted(T, 5, "right") - 1]
    k = k[0]; p, q = (1., 0.) if k == 0 else (s[k - 1], T[k - 1]); return q + (T[k] - q) * (p - .5) / (p - s[k]), s[max(np.searchsorted(T, 5, "right") - 1, 0)]
V = {a: (np.array(km(r, np.ones(len(r[0])))), np.array([km(r, g[np.searchsorted(U, r[2])].astype(float)) for g in G])) for a, r in R.items()}
for a in A: d, e = V[a][0] - V[A[0]][0], (V[a][1] - V[A[0]][1]).std(0); print(f"  {a}: median {V[a][0][0]:.2f} mm ({d[0]:+.2f} +- {e[0]:.2f}), followed 5 mm {V[a][0][1]:.3f} ({d[1]:+.3f} +- {e[1]:.3f}); own error {V[a][1][:, 0].std():.2f} mm")
