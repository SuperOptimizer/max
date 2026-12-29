"""irfrag.py: the infrared ink of fragments 6 (PHerc51Cr4Fr8) and 5 (PHerc1667Cr1Fr3) as report-only scores: evaluation only, never trained on, never
used to choose.

  irfrag.py list DIR OUT.txt [T (192)]   the chunks of an infer run that the scored band touches (infer --list)
  irfrag.py score DIR NAME=ZARR...       ZARR: ink (u8) on vol9's grid. AUC, its SE, AP; then the paired difference to the first NAME and its SE

DIR: surf.bin (int64 n, float32 pos[n][3], nrm[n][3], uint8 ink[n]; the published inklabels.png beside the infrared photograph) and vol9.zarr (the
7.91 um DLS scan on a 9.362 um grid). At each point the volume's maximum along the normal over t = -4 .. +1 voxels: the band was set from the CT
alone, before any net was scored (the normal points to the air; mean brightness 51 outside, 60 at +1, 81 at 0, its peak 115 at -3, in fragment 6;
50, 69, 87 and 111 at -3 in fragment 5: the same band). The CT's
brightness is its mean over the same band, in its better direction. SE: bootstrap over 512^3 blocks, 1000 draws."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
from p4h import surf, tri, auc_ap
BAND = np.arange(-4, 1.001, .5)
def band(p, pos, nrm, how):
    shape = SH; r = np.zeros(len(pos), np.float32)
    for z in range(0, shape[0], 256):   # slab by slab
        i = np.nonzero((pos[:, 0] >= z) & (pos[:, 0] < z + 256))[0]
        if not len(i): continue
        lo = np.maximum(np.floor(pos[i].min(0)).astype(int) - 7, 0); hi = np.minimum(np.ceil(pos[i].max(0)).astype(int) + 8, shape); a = read(p, *lo, *(hi - lo))
        for j in range(0, len(i), 200000):
            k = i[j:j + 200000]; r[k] = how(np.stack([tri(a, pos[k] - lo + t * nrm[k]) for t in BAND], 1))
    return r
def hist(s, y, b, B):   # per block, counts of blank and ink by rank bin
    q = np.unique(np.quantile(s, np.linspace(0, 1, 2001))); v = np.searchsorted(q, s); m = len(q) + 1
    return np.bincount(b * 2 * m + y * m + v, minlength=B * 2 * m).reshape(B, 2, m).astype(float)
def auc(h): c = np.cumsum(h[0]) - h[0] / 2; return float((h[1] * c).sum() / h[1].sum() / h[0].sum())
if __name__ == "__main__":
    d = sys.argv[2]; pos, nrm, ink = surf(d); import json; SH = np.array(json.load(open(d + "/vol9.zarr/.zarray"))["shape"])
    if sys.argv[1] == "list":
        T = int(sys.argv[4]) if len(sys.argv) > 4 else 192
        c = np.unique(np.concatenate([np.unique(np.floor((pos + t * nrm + o) / T).astype(int), axis=0) for t in (-4, -1.5, 1) for o in (-1, 1)]), axis=0)
        np.savetxt(sys.argv[3], c, "%d"); print(len(c), "chunks")
    else:
        y = ink.astype(int); b = np.unique((pos // 512).astype(int), axis=0, return_inverse=True)[1].ravel(); B = b.max() + 1
        ct = band(d + "/vol9.zarr", pos, nrm, lambda s: s.mean(1)); ct = -ct if auc_ap(ct, ink)[0] < .5 else ct
        S = {n: band(p, pos, nrm, lambda s: s.max(1)) for n, p in (a.split("=", 1) for a in sys.argv[3:])}; S["CT"] = ct
        H = {n: hist(s, y, b, B) for n, s in S.items()}; W = np.random.default_rng(1).multinomial(B, np.ones(B) / B, 1000)
        D = {n: np.array([auc(np.tensordot(w, h, 1)) for w in W]) for n, h in H.items()}; f = next(iter(S))
        print(f"{len(y)} points, ink {y.mean():.4f}, {B} blocks\nname\tAUC\tSE\tAP\tless {f}\tSE")
        for n, s in S.items(): a, p = auc_ap(s, ink); print(f"{n}\t{a:.4f}\t{D[n].std():.4f}\t{p:.4f}\t{a - auc_ap(S[f], ink)[0]:+.4f}\t{(D[n] - D[f]).std():.4f}", flush=True)
