"""sheetshards.py SHEETS OUT.txt [MARGIN (14)]: the 1024^3 shards our sheets touch, as ctget.py's boxes (every second node, moved MARGIN voxels each way along each axis), and the count of each value of filled.png."""
import glob, os, sys
import numpy as np, tifffile
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
G = 32
def one(d):
    a = [tifffile.imread(f"{d}/{c}.tif")[::2, ::2].ravel() for c in "zyx"]; ok = (a[0] >= 0) & (a[1] >= 0) & (a[2] >= 0); a = [v[ok].astype(np.int32) for v in a]; b = np.zeros(G ** 3, bool); m = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    for k in range(3):
        for s in (-m, m): c = [np.maximum(v + (s if j == k else 0), 0) >> 10 for j, v in enumerate(a)]; b |= np.bincount((c[0] * G + c[1]) * G + c[2], minlength=G ** 3) > 0
    return b, np.bincount(np.array(Image.open(d + "/filled.png")).ravel(), minlength=256)
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as e: R = list(e.map(one, sorted(os.path.dirname(f) for f in glob.glob(sys.argv[1] + "/*/x.tif"))))
    b = np.any([r[0] for r in R], 0); n = sum(r[1] for r in R); K = [(int(i) // G // G, int(i) // G % G, int(i) % G) for i in np.flatnonzero(b)]; print(len(R), "sheets,", len(K), "shards; filled.png", {i: int(v) for i, v in enumerate(n) if v})
    open(sys.argv[2], "w", newline="\n").write("".join("%d,%d,%d,%d,%d,%d\n" % (*[v * 1024 for v in k], *[v * 1024 + 1 for v in k]) for k in K))
