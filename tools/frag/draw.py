"""draw.py SEGDIR CT/0 UW OUT z=Z,Y0,X0,H,W[,ZOOM] ...: tifxyz sheets drawn where they cross a z slice of the CT, a colour a sheet, its name at the ends; solid as segmented, dots where filled"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from look import box, PAL
from PIL import Image, ImageDraw
def rd(f): return np.asarray(Image.open(f))
if __name__ == "__main__":
    seg, ct, uw, out = sys.argv[1:5]; S = []
    for d in sorted(glob.glob(seg + "/s[0-9]*")):
        if os.path.exists(d + "/z.tif"): S.append((os.path.basename(d), rd(d + "/x.tif"), rd(d + "/y.tif"), rd(d + "/z.tif"), rd(d + "/filled.png") if os.path.exists(d + "/filled.png") else None))
    for n, a in enumerate(sys.argv[5:]):
        q = list(map(int, a[2:].split(","))); z, y0, x0, h, w = q[:5]; s = q[5] if len(q) > 5 else 1
        im = np.repeat(np.repeat(np.clip((box(uw, ct, z, y0, x0, 1, h, w)[0].astype(int) - 50) * 1.4, 0, 255).astype(np.uint8), s, 0), s, 1); I = Image.fromarray(np.stack([im] * 3, -1)); D = ImageDraw.Draw(I)
        for t, (nm, X, Y, Z, F) in enumerate(S):
            v = Z > 0; m = v[:-1] & v[1:] & ((Z[:-1] - z) * (Z[1:] - z) <= 0) & (Z[:-1] != Z[1:]); r, c = np.nonzero(m)
            if not len(r): continue
            f = (z - Z[r, c]) / (Z[r + 1, c] - Z[r, c]); x = ((1 - f) * X[r, c] + f * X[r + 1, c] - x0) * s; y = ((1 - f) * Y[r, c] + f * Y[r + 1, c] - y0) * s; o = np.argsort(c, kind="stable"); r, c, x, y = r[o], c[o], x[o], y[o]; g = np.ones(len(r), bool) if F is None else F[r, c] == 90; col = tuple(int(u) for u in PAL[(t * 3) % 9]); last = None
            for i in range(len(r) - 1):
                if not (-20 < x[i] < w * s + 20 and -20 < y[i] < h * s + 20): continue
                if c[i + 1] - c[i] == 1 and abs(y[i + 1] - y[i]) < 14 * s:
                    if g[i] and g[i + 1]: D.line((x[i], y[i], x[i + 1], y[i + 1]), fill=col)
                    else: D.point((x[i], y[i]), fill=col)
                if 0 <= x[i] < w * s and 0 <= y[i] < h * s and (last is None or x[i] - last > 330): D.text((x[i], y[i] - 11), nm[1:], fill=col); last = x[i]
        I.save(f"{out}{n}.png")
