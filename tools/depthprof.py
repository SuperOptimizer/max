"""depthprof.py CT LABELS DIR UM [NAME=PRED.zarr...]: at the places of DIR/boxes.txt (sheetpick.py): how deep the labels lie in their sheet. By depth d along the sheet's normal (voxels from the labelled layer's middle; + is away from the
scroll's middle, which is taken as the middle of the volume's cross-section): the scan's mean brightness (the sheet is where it is bright), and the AUC of labelled ink against the written face's blank of the brightness, of its
roughness (standard deviation over 5 voxels in the plane) and of each net's ink. Two places are two samples: read shapes, not decimals"""
import json, os, sys
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
from sheetpick import sheet
from p4h import auc_ap
ct, la, d_, um = *sys.argv[1:4], float(sys.argv[4]); N = [a.split("=", 1) for a in sys.argv[5:]]; sh = json.load(open(la + "/.zarray"))["shape"]; D = list(range(-16, 17, 2))
for k, l in enumerate(open(d_ + "/boxes.txt")):
    b = [int(v) for v in l.split(",")]; a = read(la, *b[:6]); a = a * sheet(a, np.array(b[6:])); q = np.argwhere(a > 0).astype("f4"); y = a[a > 0] == 255; o = q.mean(0); w, v = np.linalg.eigh(np.cov((q - o)[::max(1, len(q) // 200000)].T)); R = v[:, ::-1].T.copy()
    c = np.array([0, sh[1] / 2 - b[1], sh[2] / 2 - b[2]]); R[2] *= -np.sign((R[2] * (c - o) * [0, 1, 1]).sum())   # the normal points away from the axis
    t = (q - o) @ R.T; u = np.floor(t[:, :2]).astype(int); u -= u.min(0); H, W = u.max(0) + 1; j = u[:, 0] * W + u[:, 1]; n = np.bincount(j, minlength=H * W); h = (np.bincount(j, t[:, 2], minlength=H * W) / np.maximum(n, 1)).reshape(H, W); i = (np.bincount(j, y, minlength=H * W) / np.maximum(n, 1)).reshape(H, W); on = (n > 0).reshape(H, W)
    g = lambda z, s: nd.gaussian_filter(np.where(on, z, 0), s) / np.maximum(nd.gaussian_filter(on.astype("f4"), s), 1e-3); h = np.where(on, g(h, 2), g(h, 6)); mn = np.floor(t[:, :2].min(0)); gy, gx = np.gradient(g(h, 4)); nz = 1 / np.sqrt(1 + gy ** 2 + gx ** 2)
    U, V = np.mgrid[:H, :W]; at = lambda e: o[:, None, None] + R[0][:, None, None] * (U + mn[0] + .5 - e * gy * nz) + R[1][:, None, None] * (V + mn[1] + .5 - e * gx * nz) + R[2][:, None, None] * (h + e * nz)
    Y = i[on] > .5; m = on; print(f"place {k}: ink {Y.mean():.2f}\nd\tscan\tbrightness\troughness\t" + "\t".join(n for n, _ in N)); S = [("ct", read(ct, *b[:6]).astype("f4"))] + [(n, read(f, *b[:6]).astype("f4")) for n, f in N]
    for e in D:
        X = at(e); z = nd.map_coordinates(S[0][1], X, order=1); m1 = nd.uniform_filter(z, 5); r = np.sqrt(np.maximum(nd.uniform_filter(z * z, 5) - m1 ** 2, 0)); f = lambda z: auc_ap(nd.uniform_filter(z, 5)[on].astype("f8"), Y)[0]
        print(f"{e:+d}\t{z[on].mean():.0f}\t{f(z):.3f}\t{f(r):.3f}\t" + "\t".join(f"{f(nd.map_coordinates(p, X, order=1)):.3f}" for _, p in S[1:]), flush=True)
