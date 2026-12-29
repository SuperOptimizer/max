"""mapsure.py [DIR (dl/teach/maps)]: for each segment with both published Reader maps (u8 / 255): cm2 read, where both are over .45 (ink), both under .30 within 1.5 mm of such ink and
more than 6 pixels from it (blank), and how alike they are. A first look at what the free maps hold, before their surfaces are checked on the CT."""
import glob, re, sys, os
import numpy as np, tifffile
from scipy import ndimage as ndi
D = sys.argv[1] if len(sys.argv) > 1 else "dl/teach/maps"; T = {}
print("scroll\tsegment\tread cm2\tv3 >.45\tv4 >.45\tink cm2\tblank cm2\tr v3 v4\tink of the union")
for f in sorted(glob.glob(D + "/**/*reader-v3*.tif", recursive=True)):
    g = glob.glob(re.sub(r"\d{14}-reader-v3", "*-reader-v4", f).replace("[", "[[]")); s = os.path.basename(f).split("-"); um = float(re.search(r"-(\d+\.\d+)um-", os.path.basename(f))[1])
    if not g: print(s[0], s[1], "no v4 map"); continue
    a, b = tifffile.imread(f), tifffile.imread(g[0]); c = (um * 1e-4) ** 2
    if a.shape != b.shape: print(s[0], s[1], "shapes differ", a.shape, b.shape); continue
    ok = (a > 0) | (b > 0); i = (a > 115) & (b > 115); u = (a > 115) | (b > 115); L, n = ndi.label(i); k = np.bincount(L.ravel(), minlength=n + 1) * c > .002; k[0] = 0; i = k[L]
    d = ndi.distance_transform_edt(~i) if i.any() else np.full(a.shape, 1e9); bl = ok & (a < 77) & (b < 77) & (d > 6) & (d < 1500 / um)
    r = np.corrcoef(a[ok][::7].astype(np.float32), b[ok][::7].astype(np.float32))[0, 1]; v = np.array([ok.sum(), (a > 115).sum(), (b > 115).sum(), i.sum(), bl.sum()]) * c
    T[s[0]] = T.get(s[0], 0) + v; print(s[0], s[1], *("%.2f" % x for x in v), "%.2f" % r, "%.2f" % (i.sum() / max(u.sum(), 1)), sep="\t", flush=True)
for s, v in T.items(): print("ALL", s, *("%.2f" % x for x in v), sep="\t")
