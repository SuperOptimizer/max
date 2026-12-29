"""dense.py ZONE OUT [SHARE (.42)] [WIDTH (1.3)]: the votes' canvases (votes0139.py) without the places where the nets go dark together. The limits are what letters look like on hand-made labels (lab/letterlook.py, organisers' and Studio's
labels of 1667, Paris 4, 0009B and 0139; 45 cm2 of ink): within about 5 mm (a Gaussian, sigma 2.1 mm) of an inked pixel ink is .30 to .37 of what is known at the median, .39 to .48 at 95%; a stroke is .9 mm wide at the median, 1.3 to 1.5
at 99%. A patch of ink stays if round it ink is at most SHARE of ink and vouched blank together (mean over its pixels), and no more than a tenth of its pixels lie where the stroke is over WIDTH mm wide (twice the greatest distance to
the ink's edge within 1 mm). Other ink becomes unknown, and so does blank within 1 mm of it. Prints cm2 before and after."""
import glob, os, shutil, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None; I, O = sys.argv[1:3]; S = float(sys.argv[3]) if len(sys.argv) > 3 else .42; WD = float(sys.argv[4]) if len(sys.argv) > 4 else 1.3; UM = 9.362; A = (UM * 1e-4) ** 2
def one(d):
    n = os.path.basename(d); rd = lambda k: np.array(Image.open(f"{d}/{k}.png")) > 0; ink, v = rd("ink"), rd("vouched"); H, W = ink.shape; m = lambda a: a.reshape(H // 4, 4, W // 4, 4).mean((1, 3)); u = 4 * UM / 1000; G = lambda a: ndi.gaussian_filter(m(a).astype(np.float32), 2.1 / u, mode="constant"); up = lambda a: np.kron(a, np.ones((4, 4), np.float32))
    a, b = G(ink), G(v & ~ink); w = ndi.maximum_filter(2 * u * ndi.distance_transform_edt(m(ink) > .5), int(2 / u) | 1); L, k = ndi.label(ink, np.ones((3, 3))); i = np.arange(1, k + 1); keep = ink; o = f"{O}/{n}"
    if k: x, y = ndi.mean(up(a / np.maximum(a + b, 1e-6)), L, i) <= S, ndi.mean(up((w > WD).astype(np.float32)), L, i) <= .1; keep = np.concatenate([[False], x & y])[L]; c = [ink.sum() * A, (ink & ~np.concatenate([[False], x])[L]).sum() * A, (ink & ~np.concatenate([[False], y])[L]).sum() * A]
    else: c = [0, 0, 0]
    bad = ink & ~keep; bl = v & ~ink & ~(ndi.distance_transform_edt(~bad) < 1000 / UM if bad.any() else bad); shutil.copytree(d, o); Image.fromarray(keep.astype(np.uint8) * 255).save(o + "/ink.png"); Image.fromarray((keep | bl).astype(np.uint8) * 255).save(o + "/vouched.png"); q = np.array(Image.open(d + "/code.png")); q[bad] = 0; Image.fromarray(q).save(o + "/code.png")
    return n, c[0], keep.sum() * A, (v & ~ink).sum() * A, bl.sum() * A, *c[1:]
if __name__ == "__main__":
    os.makedirs(O)
    with ProcessPoolExecutor(6) as e: R = list(e.map(one, sorted(d.replace("\\", "/").rstrip("/") for d in glob.glob(I + "/*/"))))
    for r in sorted(R, key=lambda r: -r[1])[:20]: print(r[0], "ink %.2f -> %.2f, blank %.2f -> %.2f; out for the share %.2f, for the width %.2f" % r[1:])
    print("all: ink %.2f -> %.2f, blank %.2f -> %.2f cm2; out for the share %.2f, for the width %.2f" % tuple(np.sum([r[1:] for r in R], 0)))
