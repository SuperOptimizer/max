"""place2.py OLDURL NEWURL ROOT Z Y X MZ: where a block (384 x 768 x 768 at Z Y X of the old volume) lies in the new one, as placev.py for PHerc0358; the packed files go to ROOT/old and ROOT/new; Z - MZ .. Z + 384 + MZ must lie below the bar with its whole files"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import placev as W
OU, NU, R = sys.argv[1:4]; o = np.array([int(v) for v in sys.argv[4:7]]); mz = int(sys.argv[7]); n = np.array([384, 768, 768]); m = np.array([mz, 48, 48]); lo, hi = o - m, o + n + m; Q = 1024
def files(a, b): return ["zarr.json"] + [f"c/{i}/{j}/{k}" for i in range(a[0] // Q, (b[0] - 1) // Q + 1) for j in range(a[1] // Q, (b[1] - 1) // Q + 1) for k in range(a[2] // Q, (b[2] - 1) // Q + 1)]
B = []
for u, z, a, b in ((OU, R + "/old/", o, o + n), (NU, R + "/new/", lo, hi)): os.makedirs(z, exist_ok=True); W.U, W.Z = u, z; K = files(a, b); print(K); W.fetch(K); B.append(W.box(z, a, tuple(b - a)).astype("f4"))
A, B = B; print("means", A.mean(), B.mean(), "zero", (A == 0).mean(), (B == 0).mean()); W.match(A, B, m)
