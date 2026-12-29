"""dropcells.py IN.zarr OUT.zarr MARKS.tsv SHEET,SHEET...: a copy of a fragment's label volume (and of its -c8) without the 128^3 cells that hold any face of the SHEETs (MARKS: z y x own place sheets, a line a cell): they become unknown. Whole chunks go, the others are
hard links; in the -c8 the 16^3 voxels of each cell are set to 0. Needs numpy and libzstd (ctypes)"""
import ctypes, ctypes.util, json, os, sys
import numpy as np
a, b, marks, sh = sys.argv[1:5]; sh = set(sh.split(",")); Z = ctypes.CDLL(ctypes.util.find_library("zstd")); Z.ZSTD_compressBound.restype = Z.ZSTD_compress.restype = Z.ZSTD_decompress.restype = ctypes.c_size_t
def dec(q, n): o = ctypes.create_string_buffer(n); assert Z.ZSTD_decompress(o, ctypes.c_size_t(n), q, ctypes.c_size_t(len(q))) == n; return np.frombuffer(o.raw, np.uint8)
def enc(v): v = v.tobytes(); m = Z.ZSTD_compressBound(ctypes.c_size_t(len(v))); o = ctypes.create_string_buffer(m); r = Z.ZSTD_compress(o, ctypes.c_size_t(m), v, ctypes.c_size_t(len(v)), 5); assert 0 < r <= m; return o.raw[:r]
D = {tuple(map(int, w[:3])) for w in (l.rstrip("\n").split("\t") for l in open(marks).readlines()[1:]) if set(w[5].split(",")) & sh}
c8 = lambda p: p.replace(".zarr", "-c8.zarr"); m = json.load(open(a + "/.zarray")); assert m["chunks"] == [128] * 3 and m["compressor"]["id"] == "zstd"; sep = m.get("dimension_separator", "."); assert sep == "."
os.makedirs(b); n = k = 0
for f in os.listdir(a):
    if f[0] != "." and tuple(map(int, f.split("."))) in D: n += 1; continue
    os.link(f"{a}/{f}", f"{b}/{f}"); k += f[0] != "."
os.makedirs(c8(b)); e = 0
for f in os.listdir(c8(a)):
    if f[0] == ".": os.link(f"{c8(a)}/{f}", f"{c8(b)}/{f}"); continue
    q = tuple(map(int, f.split("."))); v = dec(open(f"{c8(a)}/{f}", "rb").read(), 128**3).reshape(128, 128, 128).copy()
    for z in range(8):
        for y in range(8):
            for x in range(8):
                if (q[0] * 8 + z, q[1] * 8 + y, q[2] * 8 + x) in D: s = v[16 * z:16 * z + 16, 16 * y:16 * y + 16, 16 * x:16 * x + 16]; e += int((s > 0).sum()); s[:] = 0
    open(f"{c8(b)}/{f}", "wb").write(enc(v))
print(f"{len(D)} cells named, {n} chunks dropped, {k} kept, {e} coarse voxels cleared")
