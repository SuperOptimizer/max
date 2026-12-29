"""valcmp.py BASE.bin NAME=FILE.bin... [--names A,B,..]: held-out scores of train --val's crops (val-STEP.bin), with their spread. AUC of ink against the blank of the
written face, all of an item's crops pooled; +-: a bootstrap over blocks of 512^3 voxels of the scan (2,000 draws, the same for every file, so differences are paired). It
holds how much the score hangs on which places were labelled, not what another seed of the training would change."""
import sys
import numpy as np
D = np.dtype([("item", "<i4"), ("at", "<i4", 3), ("h", "<i4", (3, 256))])
def auc(p, n):
    p, n = p.astype(float), n.astype(float); return (p * (np.cumsum(n, -1) - n / 2)).sum(-1) / np.maximum(p.sum(-1) * n.sum(-1), 1)
a = sys.argv[1:]; names = None
if "--names" in a: i = a.index("--names"); names = a[i + 1].split(","); del a[i:i + 2]
F = [("base", np.fromfile(a[0], D))] + [(x.split("=", 1)[0], np.fromfile(x.split("=", 1)[1], D)) for x in a[1:]]; b = F[0][1]; F = [(n, f[np.isin(f["item"], b["item"])]) for n, f in F]   # (an item scored later than the base was: left out)
for n, f in F: assert len(f) == len(b) and (f["at"] == b["at"]).all() and (f["item"] == b["item"]).all(), n + ": other crops"
for it in np.unique(b["item"]):
    m = b["item"] == it; _, g = np.unique(b["at"][m] // 512, axis=0, return_inverse=True); g = g.ravel(); G = g.max() + 1; r = np.random.default_rng(1)
    W = np.stack([np.bincount(r.integers(0, G, G), minlength=G) for _ in range(2000)]); S = {}; O = {}
    for n, f in F: h = np.zeros((G, 2, 256)); np.add.at(h, g, f["h"][m][:, :2]); O[n] = auc(h[:, 0].sum(0), h[:, 1].sum(0)); S[n] = auc(np.tensordot(W, h[:, 0], 1), np.tensordot(W, h[:, 1], 1))
    print(f"item {names[it] if names else it}: {m.sum()} crops in {G} blocks, ink {b['h'][m][:, 0].sum():,} blank {b['h'][m][:, 1].sum():,}")
    for n in O: d = S[n] - S["base"]; print(f"  {n:12s} {O[n]:.4f} +- {S[n].std():.4f}" + ("" if n == "base" else f"   less base {O[n] - O['base']:+.4f} +- {d.std():.4f}"))
    k = [n for n in O if n != "base"]
    for i in range(len(k)):
        for j in range(i): d = S[k[i]] - S[k[j]]; print(f"  {k[i]} less {k[j]}: {O[k[i]] - O[k[j]]:+.4f} +- {d.std():.4f}")
