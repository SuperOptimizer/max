"""sides.py SHEETS MAPS UM LABELS.zarr: how much ink the nets mark on the written side of a public mesh and on its back, on the same pixels, where a person's labels give the side (forward here). Pixels where all three nets have a value, as in soft3d.py's sheet table; each net and their mean: share over .5 and mean p, forward and reverse, over
everything read, over the hand's ink, the hand's blank (labels within 8 voxels along the normal, carried from the mesh nodes to the pixels) and the rest. 95% from 1,000 draws of blocks of 1 cm2."""
import json, os, sys
import numpy as np
A = sys.argv[1:]; S, M, UM, V = A[0], A[1], float(A[2]), A[3]; sys.argv = ["x", str(UM), S, V, "/dev/null"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import overlap as o
UMP = 9.362; B = int(1e4 / UMP); q = (UMP * 1e-4) ** 2; N = ("v3", "v4", "st"); R = []
for f in sorted(os.listdir(M)):
    if f[-4:] != ".npz" or ".tmp" in f: continue
    k = f[:-4]; z, _ = o.labelled(k); m = np.load(f"{M}/{f}"); px = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0] * UM / UMP; F = [m[n] for n in N]; K = [m[n + "r"] for n in N]; ok = np.all([v > 0 for v in F + K], 0); y, x = np.nonzero(ok)
    l = z[np.rint(y / px).astype(int).clip(0, z.shape[0] - 1), np.rint(x / px).astype(int).clip(0, z.shape[1] - 1)]; F = [(v[y, x].astype(np.float32) - 1) / 254 for v in F]; K = [(v[y, x].astype(np.float32) - 1) / 254 for v in K]; F.append(np.mean(F, 0)); K.append(np.mean(K, 0)); b = (y // B) * 1000 + x // B; u, i = np.unique(b, return_inverse=True)
    for j in range(len(u)):
        w = i == j; R.append([[[w[g := (w & c)].sum()] + [t for P in (F, K) for v in P for t in ((v[g] > .5).sum(), v[g].sum())] for c in (np.ones(len(l), bool), l == 2, l == 1, l == 0)]][0])
    print(k, "read %.1f cm2; share of the mean over .5: forward %.4f, reverse %.4f" % (ok.sum() * q, (F[3] > .5).mean(), (K[3] > .5).mean()))
R = np.array(R, float); g = np.random.default_rng(2); D = R[g.integers(0, len(R), (1000, len(R)))].sum(1); T = R.sum(0); print(len(R), "blocks")
for c, n in enumerate(("everything read", "hand ink", "hand blank", "without a label")):
    print("%s, %.1f cm2" % (n, T[c, 0] * q))
    for j, t in enumerate((*N, "mean of three")):
        for s, w in ((0, "share over .5"), (1, "mean p")):
            a, b = 1 + 2 * j + s, 9 + 2 * j + s; v = lambda X, i: X[..., c, i] / np.maximum(X[..., c, 0], 1); d = v(D, a) - v(D, b); print("  %-14s %-13s forward %.4f (%.4f to %.4f), reverse %.4f (%.4f to %.4f), difference %.4f (%.4f to %.4f)" % (t, w, v(T, a), *np.percentile(v(D, a), (2.5, 97.5)), v(T, b), *np.percentile(v(D, b), (2.5, 97.5)), v(T, a) - v(T, b), *np.percentile(d, (2.5, 97.5))))
