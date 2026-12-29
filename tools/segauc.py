"""segauc.py VAL.tsv FILE.bin [BASE.bin] [--canvases GLOB,...]: train --val's crops split further, on the CPU: AUC of ink against the written face's blank for the net (and BASE's) and for the scan's brightness as it is (over .5: ink is
brighter than blank), by item, or by the canvas (GLOB: HercuLabels canvas folders) most of the crop's labelled voxels lie nearest to. +-: bootstrap over blocks of 512^3. Also the share of blocks where the net is under .5."""
import glob, os, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
D = np.dtype([("item", "<i4"), ("at", "<i4", 3), ("h", "<i4", (3, 256))]); a = sys.argv[1:]; cv = None
if "--canvases" in a: i = a.index("--canvases"); cv = [d for g in a[i + 1].split(",") for d in sorted(glob.glob(g))]; del a[i:i + 2]
T = [l.rstrip("\n").split("\t") for l in open(a[0])]; F = [np.fromfile(f, D) for f in a[1:]]; b = F[0]; tree = None
for f in F: assert (f["at"] == b["at"]).all()
if cv:
    import hlabels; from scipy.spatial import cKDTree
    P = [(lambda c: c.a[c.ok])(hlabels.Canvas(d)) for d in cv]; tree = cKDTree(np.concatenate(P)); own = np.repeat(np.arange(len(P)), [len(p) for p in P]); names = [os.path.basename(d) for d in cv]
def one(i):
    it = T[b["item"][i]]; at = b["at"][i]; lo = np.maximum(at - 32, 0); l = read(it[8].split(",")[0], *lo, 192, 192, 192); c = read(it[1], *lo, 192, 192, 192); H = np.stack([np.bincount(c[(l == v) & (c > 0)], minlength=256) for v in (255, 1)]); s = b["item"][i]
    if tree is not None: q = np.argwhere((l == 255) | (l == 1)); q = q[::max(1, len(q) // 3000)] + lo; s = np.bincount(own[tree.query(q)[1]]).argmax() if len(q) else -1
    return H, s
with ThreadPoolExecutor(6) as ex: R = list(ex.map(one, range(len(b))))
C = np.stack([r[0] for r in R]); S = np.array([r[1] for r in R]); print("crops whose label counts are the trainer's:", round(float((C.sum(2) == b["h"][:, :2].sum(2)).all(1).mean()), 3))
auc = lambda h: (h[..., 0, :] * (np.cumsum(h[..., 1, :], -1) - h[..., 1, :] / 2)).sum(-1) / np.maximum(h[..., 0, :].sum(-1) * h[..., 1, :].sum(-1), 1)
print("part\tcrops\tblocks\tink\tblank\tnet\t" + ("base\t" if len(F) > 1 else "") + "scan's brightness\tblocks with net under .5")
for s in [*np.unique(S), *([None] if cv else [])]:
    m = S == s if s is not None else S >= 0; _, g = np.unique(b["at"][m] // 512, axis=0, return_inverse=True); g = g.ravel(); G = g.max() + 1; r = np.random.default_rng(1); W = np.stack([np.bincount(r.integers(0, G, G), minlength=G) for _ in range(1000)]).astype(float); o = []
    for h in [f["h"][m][:, :2] for f in F] + [C[m]]: B = np.zeros((G, 2, 256)); np.add.at(B, g, h); o.append((auc(B.sum(0)), auc(np.tensordot(W, B, 1)).std(), B))
    B = o[0][2]; k = (B.sum(2) > 2000).all(1); n = "all" if s is None else (names[s] if cv else T[s][0]); print(f"{n}\t{m.sum()}\t{G}\t{C[m][:, 0].sum()}\t{C[m][:, 1].sum()}\t" + "\t".join(f"{v:.3f} +- {e:.3f}" for v, e, _ in o) + f"\t{(auc(B[k]) < .5).sum()} of {k.sum()}", flush=True)
