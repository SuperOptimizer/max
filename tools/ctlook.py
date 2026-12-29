"""ctlook.py OUT.png NAME=CT.zarr/LEVEL,LABELS.zarr ...: scans side by side as the trainer sees them, at the labelled faces: grey-level percentiles, and the mean profile across the face (from air into papyrus,
steps of half a voxel), which shows what a reconstruction does at an edge (a dark rim: less phase retrieval). Labels give the place: faces are the steepest fall beside labelled voxels."""
import glob, os, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
R = []; T = np.arange(-10, 10.1, .5)
for a in sys.argv[2:]:
    n, r = a.split("=", 1); ct, la = r.split(","); fs = sorted(glob.glob(la + "/*.*.*")); rng = np.random.default_rng(0); H = np.zeros(256); P = []; S = []
    for i in rng.permutation(len(fs))[:24]:
        k = [int(v) * 128 for v in os.path.basename(fs[i]).split(".")]
        try: v = read(ct, *k, 128, 128, 128).astype(np.float32)
        except Exception: continue
        l = read(la, *k, 128, 128, 128)
        if (v > 0).mean() < .3: continue
        H += np.bincount(v[v > 0].astype(int), minlength=256); f = ((l == 1) | (l > 127)) & (ndi.minimum_filter(v, 25) > 0); f[:14] = f[-14:] = 0; f[:, :14] = f[:, -14:] = 0; f[:, :, :14] = f[:, :, -14:] = 0; q = np.argwhere(f)
        if len(q) < 100: continue
        q = q[rng.choice(len(q), min(400, len(q)), False)].astype(np.float32); g = np.stack([ndi.gaussian_filter(v, 2, order=o) for o in np.eye(3, dtype=int)], -1); u = -g[tuple(q.astype(int).T)]; u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-6
        p = np.stack([ndi.map_coordinates(v, (q + t * u).T, order=1) for t in T], 1); d = p[:, 14:26] - p[:, 15:27]; e = d.argmax(1) + 14   # the steepest fall within 3 voxels
        b = np.arange(-12, 13); ok = (e >= 12) & (e < len(T) - 12); p = p[np.arange(len(p))[:, None], np.clip(e[:, None] + b, 0, len(T) - 1)][ok]; clean = p[:, 17:].std(1) < 14; P.append(p[clean])   # open air in front
    P = np.concatenate(P); c = np.cumsum(H) / H.sum(); m = P.mean(0); air, pap = m[20:].mean(), m[:8].mean()
    print(n, "grey 1 5 25 50 75 95 99%:", [int(np.searchsorted(c, q)) for q in (.01, .05, .25, .5, .75, .95, .99)], "| faces with open air", len(P), "profile in to out, half voxels:", m[::2].round().astype(int).tolist(), "| rim: lowest beside the edge less open air %.0f, of the step %.0f" % (m[12:20].min() - air, pap - air)); R.append((n, H / H.sum(), m))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for n, h, m in R: ax[0].plot(np.convolve(h, np.ones(5) / 5, "same"), label=n); ax[1].plot(np.arange(-12, 13) / 2, m, label=n)
ax[0].set_xlabel("grey level"); ax[0].set_ylabel("share of voxels"); ax[1].set_xlabel("voxels outward from the papyrus edge"); ax[1].set_ylabel("grey level"); ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(sys.argv[1], dpi=90)
