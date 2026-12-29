"""shardboxes.py OUT.txt SIZE MARGIN form CANVASDIR ...: the blocks of SIZE^3 that canvases touch, moved MARGIN voxels each way along each axis; form: box (ctget.py's boxes) or key (z/y/x a line)"""
import sys
import numpy as np, tifffile
from concurrent.futures import ProcessPoolExecutor
O, S, M, F = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
def one(d):
    a = np.stack([tifffile.imread(f"{d}/surface/{c}.tif")[::4, ::4] for c in "zyx"], -1); a = a[(a != -1).all(-1)]; R = set()
    for e in (-M, M):
        for k in range(3): q = a.copy(); q[:, k] += e; R |= set(map(tuple, np.unique((np.maximum(q, 0) // S).astype(int), axis=0).tolist()))
    return R
if __name__ == "__main__":
    R = set()
    with ProcessPoolExecutor(16) as e:
        for s in e.map(one, sys.argv[5:]): R |= s
    open(O, "w").write("".join(("%d,%d,%d,%d,%d,%d\n" % (z * S, y * S, x * S, z * S + 1, y * S + 1, x * S + 1)) if F == "box" else "%d/%d/%d\n" % (z, y, x) for z, y, x in sorted(R))); print(len(R), "blocks of", S)
