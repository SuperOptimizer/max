"""marks.py PARTS ORDERS.tsv OUT.tsv: for every cell of 128^3 of a fragment's soft volume (soft3d.py's NAME.parts), how the reading order of the sheets in it was decided: z y x of the cell, face voxels from sheets decided by themselves (rows, or seen by eye), face voxels from sheets decided only by their place in
the stack, and the sheets. With it the weaker cells can be taken out later without building the volume again."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
P, OR, O = sys.argv[1:4]; H = {l.split("\t")[0]: l.split("\t")[2] for l in open(OR).read().split("\n")[1:] if l}
def one(c):
    n = [0, 0]; F = sorted(os.listdir(f"{P}/{c}"))
    for f in F: v = np.frombuffer(Zstd().decode(open(f"{P}/{c}/{f}", "rb").read()), np.uint8); n[H[f] == "place"] += int(((v > 0) & (v != 2)).sum())
    return [int(v) for v in c.split(".")], n, F
if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))) as e: R = sorted(e.map(one, [c for c in os.listdir(P) if c[-5:] != ".json"], chunksize=8))
    open(O, "w", newline="\n").write("z\ty\tx\town\tplace\tsheets\n" + "".join("%d\t%d\t%d\t%d\t%d\t%s\n" % (*c, *n, ",".join(F)) for c, n, F in R)); s = np.array([n for _, n, _ in R]); print(f"{len(R)} cells: face voxels from sheets decided by themselves {s[:, 0].sum()}, by place {s[:, 1].sum()}; cells with only the first {(s[:, 1] == 0).sum()}, only the second {(s[:, 0] == 0).sum()}")
