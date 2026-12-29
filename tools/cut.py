"""cut.py OUT z y x N CT A B: the box N^3 at z y x of the CT and both teachers as an item of its own (raw zarrs), for the overfit test:
OUT/items.tsv, and OUT/bad.tsv with the teachers moved 24 voxels along each axis (its fit is memory of the box, not alignment)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
o, z, y, x, n = sys.argv[1], *map(int, sys.argv[2:6]); os.makedirs(o, exist_ok=True)
def zarr(p, a):
    os.makedirs(p, exist_ok=True); a.tofile(p + "/0.0.0")
    json.dump(dict(zarr_format=2, shape=a.shape, chunks=a.shape, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None), open(p + "/.zarray", "w"))
v = [read(p, z, y, x, n, n, n) for p in sys.argv[6:9]]
for k, a in zip("cab", v): zarr(f"{o}/{k}", a)
for k, a in zip("ab", v[1:]): zarr(f"{o}/{k}x", np.roll(a, (24, 24, 24), (0, 1, 2)))
for f, t in (("items", ""), ("bad", "x")): open(f"{o}/{f}.tsv", "w", newline="\n").write(f"box\t{o}/c\t{o}/a{t},{o}/b{t}\t-\t-\t1\t9.6\toverfit\n")
