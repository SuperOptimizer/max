"""nearblank.py OUT CM2 ZONE...: vote canvases (stripseg.py's zones) with the vouched blank cut down to CM2 in all: the blank nearest to kept ink on its own canvas is taken first (one distance for all canvases), none on canvases without ink.
Ink is untouched. Copies each canvas to OUT/NAME. Prints the distance and the canvases left."""
import glob, os, shutil, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
Image.MAX_IMAGE_PIXELS = None; U = .009362; E = np.arange(0, 60, .05)
def dist(d): r = lambda k: np.array(Image.open(f"{d}/{k}.png")) > 0; ink, v = r("ink"), r("vouched"); return ink, v, ndi.distance_transform_edt(~ink) * U if ink.any() else None
def hist(d): ink, v, t = dist(d); return np.zeros(len(E) - 1) if t is None else np.histogram(t[v & ~ink], E)[0] * U * U / 100
def cut(a):
    d, o, m = a; ink, v, t = dist(d)
    if t is None: return 0
    shutil.copytree(d, o); Image.fromarray((ink | v & (t <= m)).astype(np.uint8) * 255).save(o + "/vouched.png"); return 1
if __name__ == "__main__":
    O, C, D = sys.argv[1], float(sys.argv[2]), [d.replace("\\", "/") for z in sys.argv[3:] for d in sorted(glob.glob(z + "/*"))]; os.makedirs(O)
    with ProcessPoolExecutor(6) as e: h = np.cumsum(sum(e.map(hist, D))); i = int(np.searchsorted(h, C)); m = E[min(i + 1, len(E) - 1)]; n = sum(e.map(cut, [(d, f"{O}/{os.path.basename(d)}", m) for d in D]))
    print("blank within %.2f mm of ink: %.2f of %.2f cm2; %d of %d canvases have ink" % (m, h[min(i, len(h) - 1)], h[-1], n, len(D)))
