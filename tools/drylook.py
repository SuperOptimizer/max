"""drylook.py ITEMS.tsv OUTDIR [N (320)] [PNG]: src/train.c's own loader without a GPU (--dry, in runs of 16 crops): per item the mean share of a crop's voxels that are CT > 0, unknown, and of
the known: ink (over .5), soft, blank on the face (1), blank by place (2); the lowest CT share; crops with a cut-off (a plane inside the crop where CT stops); four crops an item as pictures"""
import collections, os, subprocess, sys
import numpy as np
from PIL import Image
it, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 320; png = sys.argv[4] if len(sys.argv) > 4 else None; exe = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "train" + (".exe" if os.name == "nt" else ""))
D = collections.defaultdict(list); V = collections.defaultdict(list); P = 192
for s in range(0, N, 16):
    r = subprocess.run([exe, it, out, "--dry", "16", "--skip", str(s)], capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stderr)
    if not s: print(r.stderr.strip())
    for l in open(out + "/dry.tsv"):
        t = l.split("\t"); a = np.fromfile(f"{out}/crop-{t[0]}.u8", np.uint8); c, g = a[:P ** 3].reshape(P, P, P), a[P ** 3:].reshape(P, P, P); n = max((g > 0).sum(), 1)
        cut = 0
        for ax in range(3):   # a slab that is all 0 next to one that is mostly CT: the mark of a missing shard (or of the scan's own end)
            u = (c > 0).mean(tuple(i for i in range(3) if i != ax)); cut |= bool(((u[1:] < .01) & (u[:-1] > .3)).any() | ((u[:-1] < .01) & (u[1:] > .3)).any())
        D[t[1]].append([(c > 0).mean(), (g == 0).mean(), (g > 127).sum() / n, ((g > 2) & (g < 128)).sum() / n, (g == 1).sum() / n, (g == 2).sum() / n, cut, (g > 127).any()])
        if len(V[t[1]]) < 4 and (g > 127).sum() > 5000:
            z = (g > 127).sum((1, 2)).argmax(); b = np.stack([c[z]] * 3, -1).astype(float); m = b.copy()
            for w, q in ((g[z] > 127, (255, 30, 30)), (g[z] == 1, (40, 90, 255)), (g[z] == 2, (40, 220, 90))): m[w] = m[w] * .5 + np.array(q) * .5
            V[t[1]].append(np.concatenate([np.kron(k.astype(np.uint8), np.ones((2, 2, 1), np.uint8)) for k in (b, m)], 0))
for k, d in D.items(): d = np.array(d, float); print("%s: %d crops; CT > 0 %.4f (lowest %.3f); unknown %.4f; of the known: ink %.3f soft %.3f blank on the face %.3f by place %.3f; with a cut-off %d; with ink %d" % (k, len(d), d[:, 0].mean(), d[:, 0].min(), *d[:, 1:6].mean(0), d[:, 6].sum(), d[:, 7].sum()))
if png: Image.fromarray(np.concatenate([np.concatenate(v, 1) for v in V.values() if len(v) == 4])).save(png)
