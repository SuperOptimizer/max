"""windzarr.py DIR: src/windzarr.c, src/windzarr.h and tools/readwind.py on a made volume (sh tests/windzarr.sh builds the programs and calls it). Layers as uw dense writes them, at an odd place, one of them thin, become a zarr group; the converter's own check, both forms read by
readwind, the C reader's boxes and chunks, and, where zarr is installed, zarr itself must tell the same. A shard that is cut short or gone, a flipped byte and an unfinished group are refused. Needs numpy, zstandard and volcomp_zarr (VOLCOMP_LIB)."""
import json, os, shutil, subprocess, sys
import numpy as np, zstandard
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/tools"); import readwind
d = sys.argv[1]; X = ".exe" if os.name == "nt" else ""; Z0, Y0, X0 = 84, 37, 1000; NZ = (64, 64, 20); NY, NX = 150, 200; os.makedirs(d + "/v/layers"); rng = np.random.default_rng(5)
z, y, x = np.mgrid[:sum(NZ), :NY, :NX].astype("f4"); q = np.hypot(y - 75 + z / 20, x - 90); W = (256 * (q / 9 + np.arctan2(y - 75, x - 90) / 6.2832 + .1 * np.sin(z / 9))).astype("i4"); K = np.where(q > 88, 5, np.where(np.sin(q * 1.4) > 0, 1, 2)).astype("u1"); K[(q < 20) & (z > 60)] |= 32; K[rng.random(K.shape) < .01] = 7; W[K == 5] = 77
def layer(p, z0, w, k):   # as the head of readwind.py tells it
    nz, ny, nx = w.shape; cy, cx = -(-ny // 64), -(-nx // 64); e = []; out = []; at = 0
    for c in range(cy):
        for b in range(cx):
            a = np.zeros((64,) * 3, "i4"); g = np.full((64,) * 3, 5, "u1"); s = np.s_[:, 64 * c:64 * c + 64, 64 * b:64 * b + 64]; t = w[s].shape; a[:t[0], :t[1], :t[2]] = w[s]; g[:t[0], :t[1], :t[2]] = k[s]
            if (g == 5).all(): e.append(at); continue
            f = a[0, 0, 0]; h = a.copy(); h[:, :, 1:] -= a[:, :, :-1]; h[:, 1:, 0] -= a[:, :-1, 0]; h[1:, 0, 0] -= a[:-1, 0, 0]; h[0, 0, 0] = 0; assert abs(h).max() < 32768; h = h.astype("<i2").tobytes()
            r = zstandard.compress(np.int32(f).tobytes() + h[::2] + h[1::2] + g.tobytes()); out.append(r); at += len(r); e.append(at)
    open(p, "wb").write(np.array([z0, nz, ny, nx, 64, 256, 2 * Y0, 2 * X0], "<i8").tobytes() + np.array(e, "<i8").tobytes() + b"".join(out))
a = 0
for n in NZ: layer(f"{d}/v/layers/z{Z0 + a:05d}", Z0 + a, W[a:a + n], K[a:a + n]); a += n
open(d + "/v/README.txt", "w").write("made up\n  A cell is 2 x 2 x 2 voxels of the scan 20260101000000-9.000um-made.zarr, level 1 (voxel 18.000 um), so\n")
def run(*a): return subprocess.run([str(v) for v in a], capture_output=True, text=True)
g = d + "/v/dense.zarr"; r = run(f"{R}/out/windzarr{X}", d + "/v", g, "--threads", 2); assert r.returncode == 0 and "ok:" in r.stdout, r.stdout + r.stderr; print(r.stdout.strip().split("\n")[-1])
A = json.load(open(g + "/zarr.json"))["attributes"]; assert (A["scan"], A["level"], A["voxel_um"], A["cell_um"], A["first_cell"], A["cells_inside"]) == ("20260101000000-9.000um-made.zarr", 1, 18, 36, [Z0, Y0, X0], int((K != 5).sum())), A
true = np.where(K == 5, np.nan, W / 256).astype("f4"); os.makedirs(d + "/old"); shutil.copytree(d + "/v/layers", d + "/old/layers")
for at, n in (((Z0, Y0, X0), W.shape), ((-5, 100, 1100), (140, 60, 70)), ((120, 0, 1020), (20, 300, 90)), ((0, 0, 0), (9, 9, 9)), ((300, 0, 0), (4, 4, 4))):
    w, k = readwind.window(d + "/v", at, n); w2, k2 = readwind.window(d + "/old", at, n); assert np.array_equal(k, k2) and np.array_equal(w, w2, equal_nan=True), at
    if n == W.shape: assert np.array_equal(k, K) and np.array_equal(w, true, equal_nan=True)
def test(*a): return run(f"{R}/out/windzarrtest{X}", g, *a)
r = test(); assert r.returncode == 0, r.stdout + r.stderr; print(r.stdout.strip())
try:
    import zarr
    G = zarr.open_group(g, mode="r"); s = np.s_[Z0:Z0 + sum(NZ), Y0:Y0 + NY, X0:X0 + NX]; k = G["kinds"][s]; assert np.array_equal(k, K) and np.array_equal(G["winding"][s], np.where(K == 5, 0, W)) and (G["kinds"][:Z0] == 5).all() and dict(G.attrs)["kinds"]["5"].startswith("outside"); print("zarr", zarr.__version__, "reads it")
except ImportError: print("no zarr here: not tried")
r = run(f"{R}/out/windzarr{X}", d + "/v", g); assert r.returncode == 1 and "finished group already" in r.stderr, r.stderr
assert run(f"{R}/out/windzarr{X}", d + "/v", g, "--check").returncode == 0
def refused(f, *why):   # by the C reader and by readwind
    r = test(); assert r.returncode and any(s in r.stdout for s in why), (r.returncode, r.stdout, r.stderr)
    try: readwind.window(g, (Z0, Y0, X0), W.shape); raise AssertionError(f)
    except (ValueError, RuntimeError) as e: assert not isinstance(e, AssertionError)
p = g + "/kinds/c/0/0/0"; b = open(p, "rb").read()
open(p, "wb").write(b[:-100]); refused("cut short", "damaged"); os.remove(p); refused("gone", "one of the two"); c = bytearray(b); c[len(b) // 3] ^= 4; open(p, "wb").write(c); refused("flipped", "wrong"); assert run(f"{R}/out/windzarr{X}", d + "/v", g, "--check").returncode == 1; open(p, "wb").write(b); assert test().returncode == 0
os.rename(g + "/zarr.json", d + "/j")
try: readwind.window(g, (0, 0, 0), (1, 1, 1)); raise SystemExit("an unfinished group was read")
except ValueError: pass
print("windzarr: ok")
