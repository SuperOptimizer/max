"""score.py DIR HELDLAB.pkl FILE.parquet ..: every net, the mean of three and the mean of four against hand labels on the corpus' patches (docs/labels.md). HELDLAB: {id: (file, row, um, u1 on the patch's raster: 0 unknown, 1 blank, 2 ink)}. AUC of ink against blank on the side the table calls written and on the other, patch by patch where both have
200 pixels or more, 8 pixels or more from the rim; the mean over patches, and the difference of the two means with its error over blocks of 2 cm"""
import os, pickle, sys
import numpy as np, pyarrow.parquet as pq
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
A_ = sys.argv[:]; sys.argv[1:] = A_[1:2]; import flat, patch; from uv import Flat; sys.argv = A_
D = sys.argv[1]; LAB = pickle.load(open(sys.argv[2], "rb")); K = ("v3", "v4", "st", "ks"); R = []
def auc(p, l):
    a, b = p[l == 2], p[l == 1]; o = np.argsort(np.concatenate([a, b]), kind="stable"); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b)
for f in sys.argv[3:]:
    if not set(pq.read_table(f, columns=["id"])["id"].to_pylist()) & set(LAB): continue
    for t in pq.ParquetFile(f).iter_batches(64):
        for r in t.to_pylist():
            if r["id"] not in LAB or not r["written_side"]: continue
            fi, row, um, lab = LAB[r["id"]]; u, tri, W, H = Flat(D + "/uv")(fi, row); rc = flat.lay(u, tri, W, H); px = 2 * um / patch.UMP; l = flat.pick(lab.astype(np.float32), rc, px, order=0).round().astype(int).ravel(); m = np.frombuffer(r["mask"], np.uint8).reshape(H, W); l[(ndi.distance_transform_edt(np.pad(m > 0, 1))[1:-1, 1:-1] < 8).ravel()] = 0
            if min((l == 1).sum(), (l == 2).sum()) < 200: continue
            q = {(k, s): (np.frombuffer(r[f"{k}_{s}"], np.uint8).astype(np.float32) - 1) / 254 for k in K for s in ("pos", "neg")}; w = "pos" if r["written_side"] == "+n" else "neg"; e = "neg" if w == "pos" else "pos"
            R.append((r["scroll"], r["id"], *[auc(q[k, s], l) for s in (w, e) for k in K], auc(np.mean([q[k, w] for k in K[:3]], 0), l), auc(np.mean([q[k, w] for k in K], 0), l)))
g = np.random.default_rng(2); print("papyrus patches | written side: V3 V4 Studio S | other side: V3 V4 Studio S | mean of 3, of 4, 4 less 3 with its error")
for s in sorted({r[0] for r in R}):
    v = np.array([r[2:] for r in R if r[0] == s]); d = v[:, 9] - v[:, 8]; b = np.unique(["_".join(str(int(c[1:]) // 2100) for c in r[1].split("-")[1:]) for r in R if r[0] == s], return_inverse=True)[1]; B = [d[np.isin(b, i)].mean() if 0 else np.concatenate([d[b == j] for j in i]).mean() for i in g.integers(0, b.max() + 1, (2000, b.max() + 1))]
    print(s, len(v), "|", " ".join("%.3f" % c for c in v[:, :4].mean(0)), "|", " ".join("%.3f" % c for c in v[:, 4:8].mean(0)), "| %.4f %.4f %+.4f +- %.4f (%d blocks)" % (v[:, 8].mean(), v[:, 9].mean(), d.mean(), np.std(B), b.max() + 1))
