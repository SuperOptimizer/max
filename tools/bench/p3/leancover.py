"""leancover.py BOX,BOX... ARM...: papyrus with a surface within half a spacing along its normal, by its tilt out of the upright (docs/wsm.md, "Paris 3 again", step 2 rule 2), at the same drawn places for each arm; old: version 1's crossings (old.npy), else f-ARM.npz. The test is faults.py's own (its head is run up to the drawing of places). Errors: blocks of 128 voxels, paired against the first arm"""
import sys, os, numpy as np
A = sys.argv[1:]; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "faults.py"), encoding="utf-8").read(); src = src[:src.index("XP = int(")]; Q = {a: [] for a in A[1:]}; K, L = [], []
for i, D in enumerate(A[0].split(",")):
    for a in A[1:]:
        sys.argv = ["faults.py", D] + (["old"] if a == "old" else ["new", "--field", f"{D}/f-{a}.npz"]); g = {"__name__": "x", "__file__": os.path.abspath(src[:0] or "faults.py")}; exec(src, g); rng = np.random.default_rng(45 + i); n = g["n"]; z, y, x = np.nonzero(g["pap"] & (g["pl"] > .5)); C = np.stack([z * 8 + 4., y * 4 + 2., x * 4 + 2.]); k = ((C > 26) & (C < n[:, None] - 26)).all(0); z, y, x, C = z[k], y[k], x[k], C[:, k]; m = rng.choice(len(z), 20000, replace=False); C = C[:, m]; V = g["nv"][:, z[m], y[m], x[m]].astype("f8"); no, _ = g["look"](C, V, .5 / g["den"][z[m], y[m], x[m]]); Q[a].append(no > -99999)
    K.append(i * 1000 + np.array([100, 10, 1]) @ (C // 128).astype(int)); L.append(np.degrees(np.arcsin(abs(V[0]).clip(0, 1))))
K, L = np.concatenate(K), np.concatenate(L); Q = {a: np.concatenate(v) for a, v in Q.items()}; uk, K = np.unique(K, return_inverse=True); rng = np.random.default_rng(5); G = rng.integers(0, len(uk), (400, len(uk))); b0 = A[1]
for lo, hi in ((0, 30), (30, 45), (45, 60), (60, 90), (45, 90), (0, 90)):
    s = (L >= lo) & (L < hi); c = np.bincount(K[s], None, len(uk)); T = f"  {lo:2d}-{hi} {s.mean():.3f} of the papyrus: "
    for a in A[1:]:
        q = np.bincount(K[s], Q[a][s], len(uk)); T += f"{a} {q.sum() / c.sum():.3f}"
        if a != b0: q0 = np.bincount(K[s], Q[b0][s], len(uk)); T += f" ({(q - q0).sum() / c.sum():+.3f} +- {np.std((q - q0)[G].sum(1) / c[G].sum(1)):.3f}; of what {b0} leaves open covered {(Q[a] & ~Q[b0])[s].sum() / max((~Q[b0])[s].sum(), 1):.3f})"
        T += " | "
    print(T[:-3])
