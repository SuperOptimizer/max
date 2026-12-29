"""mkmulti.py CT_L2 z y x OUT: two small volumes cut from a real scan, with targets that are only arithmetic on the CT (no ink, no papyrus meaning): for the
trainer's plumbing, never for a net that is kept. OUT/a: "teacher" = 255 where CT > 128. OUT/b, at another place: labels alone, in two slabs of 24 voxels: 255
where CT > 128, else 1 (blank), 0 (unknown) elsewhere and in every 7th column; lc: their maximum over 8^3. b's end is held out: val.tsv is b
without the hold-out, of which only that part may be scored; val.tsv on a (all trained on) must be refused. bfine.tsv: b without lc."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tools"))
from zr import read
ct, z, y, x, d = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]; n = (256, 256, 512)
def zarr(p, a):
    os.makedirs(p, exist_ok=True); json.dump(dict(zarr_format=2, shape=a.shape, chunks=a.shape, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None), open(p + "/.zarray", "w")); a.tofile(p + "/0.0.0")
a = read(ct, z, y, x, *n); b = read(ct, z + 256, y, x, *n); print("CT > 0:", (a > 0).mean(), (b > 0).mean(), "> 128:", (a > 128).mean(), (b > 128).mean())
zarr(d + "/a/ct", a); zarr(d + "/a/tg", np.where(a > 128, 255, 0).astype(np.uint8)); zarr(d + "/b/ct", b)
l = np.zeros(n, np.uint8)
for s in (60, 170): l[s:s + 24] = np.where(b[s:s + 24] > 128, 255, 1)
l[:, :, ::7] = 0; l[b == 0] = 0; zarr(d + "/b/la", l); zarr(d + "/b/lc", l.reshape(32, 8, 32, 8, 64, 8).max((1, 3, 5)))
open(d + "/hold.txt", "w").write("0 0 500 256 256 512\n")
A = f"a\t{d}/a/ct\t{d}/a/tg\t-\t-\t3\t9.6\ttest\n"; B = f"b\t{d}/b/ct\t-\t-\t{d}/hold.txt\t1\t9.6\ttest\t{d}/b/la,{d}/b/lc\t4\n"; w = lambda f, s: open(f"{d}/{f}.tsv", "w", newline="\n").write(s)
w("a", A); w("both", A + B); w("b", B); w("bfine", B.replace(",%s/b/lc" % d, "")); w("val", B.replace(d + "/hold.txt", "-"))
t = np.where(a > 128, 255, 1).astype(np.uint8); zarr(d + "/a/la", t); h = t.copy(); h[:, 128:] = 0; zarr(d + "/a/lh", h)
g = np.where(a > 128, 255, 1).astype(np.uint8); g[:, :, ::3] = 0; zarr(d + "/a/lu", g); 
L = lambda te, la, w8: f"a\t{d}/a/ct\t{te}\t-\t-\t3\t9.6\ttest\t{d}/a/{la}\t{w8}\n"
w("alab", L("-", "la", 1)); w("ahalf", L(d + "/a/tg", "lh", 1)); w("aunk", L("-", "lu", 1)); w("aunk2", L("-", "lu", 5))
