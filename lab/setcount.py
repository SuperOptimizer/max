"""setcount.py VOL.zarr UM: ink, blank and by-place voxels, their cm2, cells known"""
import os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from numcodecs import Zstd
V, um = sys.argv[1], float(sys.argv[2])
def one(f): a = np.frombuffer(Zstd().decode(open(f"{V}/{f}", "rb").read()), np.uint8); return np.array([(a > 2).sum(), (a == 1).sum(), (a == 2).sum(), (a > 0).sum() * 200 >= a.size])
if __name__ == "__main__": n = sum(ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))).map(one, [f for f in os.listdir(V) if f[0] != "."], chunksize=32)); print(V, "ink %d blank %d by place %d cells %d; ink %.2f blank %.2f cm2" % (*n, n[0] * um * um / 4e8, n[1] * um * um / 4e8))
