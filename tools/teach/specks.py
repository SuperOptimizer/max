"""specks.py ZONE/all ZONE/kept OUT [MM2 (.67)] [NEAR (0)]: dense.py's canvases with two further cuts (2026-12-24, by eye, not by a score): where dense.py took over half of a canvas's ink, the rest of its ink goes to unknown too; and pieces of ink
under MM2, about the 1st percentile of the pieces on hand-made labels (lab/pieces.py), with NEAR over 0 only those that have no larger piece (MM2 or more) within NEAR mm. Blank within 1 mm of what goes is unknown. Prints cm2 after each cut."""
import glob, os, shutil, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None; A0, K, O = sys.argv[1:4]; MM = float(sys.argv[4]) if len(sys.argv) > 4 else .67; NEAR = float(sys.argv[5]) if len(sys.argv) > 5 else 0.; U = .009362; A = U * U / 100
def one(n):
    rd = lambda d, k: np.array(Image.open(f"{d}/{n}/{k}.png")) > 0; full, ink, v = rd(A0, "ink"), rd(K, "ink"), rd(K, "vouched"); a = ink if 2 * ink.sum() >= full.sum() else np.zeros_like(ink); L, k = ndi.label(a, np.ones((3, 3))); z = np.bincount(L.ravel(), minlength=k + 1) * U * U; z[0] = 0; o = f"{O}/{n}"; ok = z >= MM
    if NEAR and k: big = ok[L]; near = ndi.distance_transform_edt(~big) * U <= NEAR if big.any() else big; ok |= np.bincount(L.ravel(), (near & a).ravel(), minlength=k + 1) > 0; ok[0] = False
    b = ok[L]; bad = ink & ~b; bl = v & ~ink & ~(ndi.distance_transform_edt(~bad) * U < 1 if bad.any() else bad); shutil.copytree(f"{K}/{n}", o); Image.fromarray(b.astype(np.uint8) * 255).save(o + "/ink.png"); Image.fromarray((b | bl).astype(np.uint8) * 255).save(o + "/vouched.png"); q = np.array(Image.open(f"{K}/{n}/code.png")); q[bad] = 0; Image.fromarray(q).save(o + "/code.png"); return ink.sum() * A, a.sum() * A, b.sum() * A, (v & ~ink).sum() * A, bl.sum() * A
if __name__ == "__main__":
    os.makedirs(O)
    with ProcessPoolExecutor(6) as e: R = np.sum(list(e.map(one, sorted(os.listdir(K)))), 0)
    print("ink %.2f; without canvases that lost over half %.2f; without small pieces %.2f; blank %.2f -> %.2f cm2" % tuple(R))
