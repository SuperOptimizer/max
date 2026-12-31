"""uwpack.py UW DIR: uw pack and unpack: a dense field cut into two slabs that share 64 planes comes back as it was, to 1/512 turn, windows of it too."""
import os, subprocess, sys
import numpy as np
U, D = os.path.abspath(sys.argv[1]), sys.argv[2]; os.makedirs(D, exist_ok=True); rng = np.random.default_rng(2); NZ, NY, NX = 236, 150, 203
z, y, x = np.meshgrid(np.arange(NZ), np.arange(NY) - 70., np.arange(NX) - 90., indexing="ij"); w = np.rint(65536 * (np.hypot(y, x) / 7 - 12 + np.sin(z / 30) + .02 * rng.normal(size=z.shape))).astype("i4"); k = rng.integers(1, 5, w.shape, "u1")
def uw(*a):
    r = subprocess.run([U, *a], capture_output=True, text=True); print(r.stdout.strip())
    if r.returncode: sys.exit(r.stderr)
def put(n, a, b): w[a:b].tofile(D + f"/{n}.w.i32"); k[a:b].tofile(D + f"/{n}.k.u8")
for f in (D + "/tail",):
    if os.path.exists(f): os.remove(f)
put("a", 0, 150); put("b", 86, NZ); o = lambda a, b: ["--org", f"{100 + 2 * a},40,60", "--dim", f"{2 * (b - a)},{2 * NY},{2 * NX}"]
uw("pack", D + "/a", D + "/v", *o(0, 150), "--tail", D + "/tail"); uw("pack", D + "/b", D + "/v", *o(86, NZ), "--tail", D + "/tail", "--last", "1")
bad = 0
for a, b, c in (((0, NZ), (0, NY), (0, NX)), ((60, 131), (33, 100), (70, 203))):
    n = (a[1] - a[0], b[1] - b[0], c[1] - c[0]); uw("unpack", D + "/v", D + "/u", "--org", f"{100 + 2 * a[0]},{40 + 2 * b[0]},{60 + 2 * c[0]}", "--dim", ",".join(str(2 * q) for q in n))
    W = np.fromfile(D + "/u.w.i32", "i4").reshape(n); K = np.fromfile(D + "/u.k.u8", "u1").reshape(n); s = (slice(*a), slice(*b), slice(*c)); e = abs(W.astype("i8") - w[s]).max(); print("largest difference, turns:", e / 65536, "kinds", (K == k[s]).mean()); bad += e > 129 or (K != k[s]).any()
P = np.stack([rng.uniform(100, 100 + 2 * NZ - 1.1, 5000), rng.uniform(40, 40 + 2 * NY - 1.1, 5000), rng.uniform(60, 60 + 2 * NX - 1.1, 5000)], 1).astype("f4"); P.tofile(D + "/p.f32"); uw("at", D + "/v", D + "/p.f32", D + "/p.out"); r = np.fromfile(D + "/p.out", np.dtype([("w", "f4"), ("k", "u1"), ("e", "3u1")])); i = np.floor((P + .5) / 2).astype(int) - [50, 20, 30]; e = abs(r["w"] - w[tuple(i.T)] / 65536).max(); print("at points:", e); bad += not e < .01 or (r["k"] != k[tuple(i.T)]).any()
try: r = subprocess.run([U, "unpack", D + "/v", D + "/u", *o(NZ - 20, NZ + 12)], capture_output=True, text=True, timeout=60); ok = r.returncode != 0 and "no layer" in r.stderr   # a window past the last layer: an error, no endless loop
except subprocess.TimeoutExpired: ok = False
print("a window past the end is refused:", ok); bad += not ok
print("uwpack:", "FAIL" if bad else "ok"); sys.exit(int(bad))
