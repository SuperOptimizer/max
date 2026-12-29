"""recode.py DIR: out/recode on a small made volume: q 0 gives it back, q 1 nearly, an empty chunk is left out, a second run leaves the files alone, and tools/rawcopy.py refuses a chunk list that comes into a barred part before it asks for anything"""
import json, os, subprocess, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/tools"); import rawcopy; from zr import read
d = sys.argv[1]; X = ".exe" if os.name == "nt" else ""; r = np.random.default_rng(3); V = np.zeros((256, 128, 128), np.uint8); g = np.mgrid[:128, :128, :128]; V[:128] = np.clip(120 + 60 * np.sin(g.sum(0) / 5) + r.normal(0, 6, (128,) * 3), 1, 255)
os.makedirs(d); json.dump(dict(zarr_format=2, shape=[256, 128, 128], chunks=[128] * 3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None, dimension_separator="."), open(d + "/.zarray", "w")); [V[128 * i:128 * i + 128].tofile(f"{d}/{i}.0.0") for i in range(2)]
def go(q): return subprocess.run([f"{R}/out/recode{X}", d, str(q), f"{d}/q{q}", "2"], input="0 0 0\n1 0 0\n", capture_output=True, text=True)
for q, most in ((0, 0), (1, 3)):
    a = go(q); assert a.returncode == 0 and "1 written" in a.stdout and "1 empty" in a.stdout, a.stdout + a.stderr; e = np.abs(read(f"{d}/q{q}", 0, 0, 0, 256, 128, 128).astype(int) - V)[:128].mean(); assert e <= most, (q, e); assert "1 there" in go(q).stdout
c = np.zeros((32, 16, 16), np.uint8); c[:16] = 255; c8 = d + "/l-c8"; os.makedirs(c8); json.dump(dict(zarr_format=2, shape=[32, 16, 16], chunks=[128] * 3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None), open(c8 + "/.zarray", "w")); f = np.zeros((128,) * 3, np.uint8); f[:32, :16, :16] = c; f.tofile(c8 + "/0.0.0")
n, k = rawcopy.cells(c8); assert n == 1 and k.sum() == 2
open(d + "/res.tsv", "w").write("scan\tscroll\tfirst_barred_z\tlast_barred_z\tlevel\tum\tsource\n20000101000000\tX\t255\tend\t0\t9\tP\n"); open(d + "/l.tsv", "w").write("\t".join(["it", d + "/20000101000000-x.zarr/0", "-", "-", "-", "1", "9", "scroll:X", f"{d}/l,{c8}", "1"]) + "\n")
def ask(*a, **k): raise AssertionError("asked for something")
rawcopy.get = ask; sys.argv = ["", d + "/res.tsv", d + "/l.tsv", "it", "1", d + "/o"]
try: rawcopy.main(); raise AssertionError("not refused")
except SystemExit as e: assert "barred from 255" in str(e), e
print("recode: ok")
