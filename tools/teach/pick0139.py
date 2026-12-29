"""pick0139.py S0139 OUT.tsv CM2 [--rest DONE.tsv]: where on 0139 all teachers run: tiles of 104 x 104 mesh nodes (5 mm) of the published segments, ranked by the area where the two published maps (2.4 um canonical, 1.1 um) both show ink
strongly (over .7), among tiles whose mesh is there for 80% or more and even (neighbouring nodes 16 to 24 fine voxels apart on 90%), up to CM2 of papyrus. The maps choose places only, the labels are the votes'.
--rest: every tile not in DONE.tsv, mesh there for half or more and even on 80%, whatever the maps show."""
import glob, os, sys
import numpy as np, tifffile
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; I, O, A = sys.argv[1], sys.argv[2], float(sys.argv[3]); DONE = {tuple(l.split('\t')[:3]) for l in open(sys.argv[5])} if '--rest' in sys.argv else None; LO, EV = (.8, .9) if DONE is None else (.5, .8); R = []; N = 104; tot = 0
for d in sorted(glob.glob(I + "/*/")):
    n = os.path.basename(d[:-1]); p = np.stack([tifffile.imread(f"{d}fine/{c}.tif") for c in "zyx"], -1).astype(np.float32); ok = (p > 0).all(-1); H, W = ok.shape
    g = [np.linalg.norm(np.diff(p, axis=a), axis=-1) for a in (0, 1)]; ev = np.zeros((H, W), bool); ev[:-1, :-1] = (np.abs(g[0][:, :-1] - 20) < 4) & (np.abs(g[1][:-1] - 20) < 4) & ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:]; ar = np.zeros((H, W)); ar[:-1, :-1] = np.where(ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:], g[0][:, :-1] * g[1][:-1], 0) * (2.399e-4) ** 2; tot += ar.sum(); M = []
    for k in ("canon", "um1"):
        f = f"{d}{k}.jpg"
        if not os.path.exists(f): break
        a = Image.open(f).convert("L"); M.append(np.asarray(a.resize((W * 5, H * 5), Image.BOX)) > 178)
    if len(M) < 2: print(n, "one map only; left out"); continue
    c0 = M[0].reshape(H, 5, W, 5).mean((1, 3)); b = (M[0] & M[1]).reshape(H, 5, W, 5).mean((1, 3))
    for i in range(0, H - N // 2, N):
        for j in range(0, W - N // 2, N): s = np.s_[i:i + N, j:j + N]; R.append((float((b[s] * ar[s]).sum()), n, i, j, float(ar[s].sum()), ok[s].sum() / N ** 2, ev[s].sum() / max(ok[s].sum(), 1), c0[s].mean()))
    print(n, H, W, "%.0f cm2, map's shape / mesh %.3f %.3f, both ink %.2f cm2" % (ar.sum(), Image.open(d + "canon.jpg").height / H, Image.open(d + "canon.jpg").width / W, (b * ar).sum()))
print("all %.0f cm2" % tot); R.sort(reverse=True); s = 0; K = []
for r in R:
    if r[5] < LO or r[6] < EV or s >= A or DONE is not None and (r[1], str(r[2]), str(r[3])) in DONE: continue
    s += r[4]; K.append(r)
print(len(R), "tiles,", len(K), "taken, %.1f cm2; both ink there %.2f cm2 of %.2f; least %.4f" % (s, sum(r[0] for r in K), sum(r[0] for r in R), K[-1][0])); import collections; print(collections.Counter(r[1].split("-")[1][:4] for r in K))
open(O, "w", newline="\n").write("segment\ti\tj\tcm2\tboth_ink_cm2\n" + "".join("%s\t%d\t%d\t%.3f\t%.4f\n" % (r[1], r[2], r[3], r[4], r[0]) for r in K))
