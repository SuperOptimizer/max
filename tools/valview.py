"""valview.py CT LABELS OUTDIR UM NAME=PREDZARR...: three places of a hand-labelled scan seen flat, for the eye only. One picture a place, side by side: CT, each net's ink (p 0 black to .5 white, always), the labels in
a panel of their own (white ink, grey blank, dark blank by place). The CT and the nets are shown over the whole patch, the labels' margins and holes too, so that no letter's shape in them comes from the labels: where the
labels are silent the sheet's height is filled in from round about (a gap is some 20 voxels; the outer rim of the patch is where labels end). A bar is 1 mm. No outline is drawn.
A place is a connected patch of labels: a plane by its main axes, the labelled layer's mean height over it, the mean of 5 voxels round that height (CT: 3).
NAME=2d:MAP.npz[+MAP.npz...]@PLACE.npz[,...]: a 2D net's maps (order "reverse", shift 0; the mean of several) laid on the picture where its mesh passes within 6 voxels; 0 .. 1 is drawn black to white there, for these are other
nets' numbers. One after a comma for each place.
valview.py CT LABELS OUTDIR UM boxes: only writes the places' boxes (z,y,x,d,h,w) to OUTDIR/boxes.txt, for infer --box."""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
ct, la, out, um = *sys.argv[1:4], float(sys.argv[4]); K, TOP = 3, .5; BX = out + "/boxes.txt"
if not os.path.exists(BX):
    c8 = la[:-5] + "-c8.zarr"; sh = json.load(open(c8 + ("/.zarray" if os.path.exists(c8 + "/.zarray") else "/zarr.json")))["shape"]; c = read(c8, 0, 0, 0, *sh)
    L, n = nd.label(nd.binary_dilation(c == c.max(), iterations=6)); W = nd.sum(c == c.max(), L, range(1, n + 1)); B = nd.find_objects(L); P = []
    for i in np.argsort(-W)[:K]: lo = [max(8 * s.start - 8, 0) for s in B[i]]; P.append(lo + [8 * s.stop + 8 - l for l, s in zip(lo, B[i])])
    os.makedirs(out, exist_ok=True); open(BX, "w", newline="\n").write("".join(",".join(map(str, p)) + "\n" for p in P)); print(n, "patches;", P)
P = [[int(v) for v in l.split(",")] for l in open(BX)]
if sys.argv[5] == "boxes": sys.exit()
def flat2(f, X):   # a 2D net's maps at the voxels X
    from scipy.spatial import cKDTree
    ms, pl = f.split("@"); Z = np.load(pl); P = nd.zoom(np.nan_to_num(Z["P"], nan=-1e6), (4, 4, 1), order=1, grid_mode=False, mode="nearest"); ok = np.isfinite(P).all(-1) & (P.min(-1) > 0); m = 0; g = X.reshape(3, -1).T; I = np.argwhere(ok)
    lo, hi = g.min(0) - 8, g.max(0) + 8; I = I[((P[ok] > lo) & (P[ok] < hi)).all(1)]; d, i = cKDTree(P[tuple(I.T)]).query(g, distance_upper_bound=6); hit = np.isfinite(d); ms = ms.split("+")
    for a in ms: a = np.load(a); a = a["reverse"][list(a["shifts"]).index(0)]; r = np.zeros(len(g)); r[hit] = np.maximum(a[tuple(np.minimum(I[i[hit]], np.array(a.shape) - 1).T)].astype("f4") - 1, 0) / 254; m = m + r / len(ms)
    return m.reshape(X.shape[1:])
N = [a.split("=", 1) for a in sys.argv[5:]]; F = ImageFont.load_default(28)
for k, p in enumerate(P):
    s = p[6:]; p = p[:6]; l = read(la, *p)
    if s: from sheetpick import sheet; l = l * sheet(l, np.array(s))   # (a place of sheetpick.py: that sheet alone)
    q = np.argwhere(l > 0).astype("f4"); o = q.mean(0); w, v = np.linalg.eigh(np.cov((q - o)[:: max(1, len(q) // 200000)].T)); R = v[:, ::-1].T   # rows: across, down, normal
    if abs(R[0, 0]) > abs(R[1, 0]): R = R[[1, 0, 2]]
    if R[1, 0] < 0: R[1] *= -1
    M = 24; t = (q - o) @ R.T; u0, v0 = np.floor(t[:, 0].min()) - M, np.floor(t[:, 1].min()) - M; H, V = int(np.ptp(t[:, 1])) + 2 * M + 2, int(np.ptp(t[:, 0])) + 2 * M + 2; j = (t[:, 1] - v0).astype(int) * V + (t[:, 0] - u0).astype(int)
    cnt = np.bincount(j, minlength=H * V).reshape(H, V).astype("f4"); s = np.bincount(j, t[:, 2], minlength=H * V).reshape(H, V).astype("f4"); h = np.zeros((H, V), "f4"); got = np.zeros((H, V), bool)
    for sg in (2, 5, 12, 30): a, b = nd.gaussian_filter(s, sg), nd.gaussian_filter(cnt, sg); g = (b > .02) & ~got; h[g] = a[g] / b[g]; got |= g   # the nearest labelled height, from wider and wider about
    ok = nd.binary_fill_holes(nd.binary_dilation(cnt > 0, iterations=M)) & got; h = np.where(ok, nd.gaussian_filter(np.where(ok, h, 0), 2) / np.maximum(nd.gaussian_filter(ok.astype("f4"), 2), 1e-3), 0)
    yy, xx = np.mgrid[:H, :V]; at = lambda d: (o[:, None, None] + R[0][:, None, None] * (xx + u0 + .5) + R[1][:, None, None] * (yy + v0 + .5) + R[2][:, None, None] * (h + d)); S = lambda a, D: np.mean([nd.map_coordinates(a.astype("f4"), at(d), order=1) for d in D], 0)
    e = 24; lo = [max(v - e, 0) for v in p[:3]]; big = lo + [v + d + e - a for v, d, a in zip(p[:3], p[3:], lo)]; o_ = o.copy(); lab = np.max([nd.map_coordinates(l, at(d), order=0) for d in (-1, 0, 1)], 0); o = o + np.array(p[:3]) - lo
    c = S(read(ct, *big), (-1, 0, 1)); a = c[ok & (c > 0)]; T = [("scan", np.clip((c - np.percentile(a, 2)) / np.ptp(np.percentile(a, [2, 98])) * 255, 0, 255) * ok)]
    for n, f in N:
        if f.startswith("2d:"): T.append((f"{n}, 2D net", 255 * flat2(f[3:].split(",")[k], at(0) + np.array(lo)[:, None, None]) * ok)); continue
        T.append((f"{n}, ink", np.clip(S(read(f, *big), range(-2, 3)) / 255 / TOP * 255, 0, 255) * ok))
    T.append(("hand labels", np.where(lab == 255, 255, np.where(lab == 1, 90, np.where(lab == 2, 45, 0)))))
    C = [np.pad(np.where(ok | (i == len(T) - 1), x, 25), ((44, 6), (6, 6)), constant_values=60) for i, (_, x) in enumerate(T)]; im = Image.fromarray(np.concatenate(C, 1).astype("u1")); D = ImageDraw.Draw(im); w_ = C[0].shape[1]; mm = 1000 / um
    for i, (n, _) in enumerate(T): D.text((i * w_ + 10, 5), n, fill=255, font=F)
    D.rectangle((w_ - 16 - mm, 32, w_ - 16, 37), fill=255); D.text((w_ - 16 - mm, 2), "1 mm", fill=255, font=F); im.save(f"{out}/place{k}.png"); print("place", k, p, im.size, [f"{x[ok].mean() / 255 * TOP:.3f}" for _, x in T[1:-1]])
