"""inmerged.py SETDIR MERGED=PART,PART... ...: is every converted label set inside the merged volume that is trained on? For each part: its ink and written-face blank voxels, and the share of each that the merged volume knows at all, and as the same.
Chunk by chunk, all chunks of 128^3; a part's chunk with no file in MERGED counts as not known."""
import glob, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from numcodecs import Zstd
def chunk(z, k):
    f = f"{z}/{k}"
    if not os.path.exists(f): return None
    b = open(f, "rb").read(); return np.frombuffer(b if len(b) == 128 ** 3 else Zstd().decode(b), "u1")
def one(a):
    p, m, k = a; x, y = chunk(p, k), chunk(m, k); r = []
    for v in (255, 1): s = x == v; r += [int(s.sum()), 0 if y is None else int((y[s] > 0).sum()), 0 if y is None else int((y[s] == v).sum())]
    return r
if __name__ == "__main__":
    print("merged\tpart\tink voxels\tknown\tas ink\tblank voxels\tknown\tas blank")
    with ProcessPoolExecutor(12) as ex:
        for a in sys.argv[2:]:
            m, ps = a.split("=")
            for p in ps.split(","):
                A = [f"{sys.argv[1]}/{q}.zarr" for q in (p, m)]; assert json.load(open(A[0] + "/.zarray"))["shape"] == json.load(open(A[1] + "/.zarray"))["shape"], p
                K = [k for k in os.listdir(A[0]) if k[0] != "."]; r = np.sum(list(ex.map(one, [(A[0], A[1], k) for k in K], chunksize=32)), 0); print(f"{m}\t{p}\t{r[0]}\t{r[1] / max(r[0], 1):.4f}\t{r[2] / max(r[0], 1):.4f}\t{r[3]}\t{r[4] / max(r[3], 1):.4f}\t{r[5] / max(r[3], 1):.4f}", flush=True)
