"""vbox0332.py SEED: two boxes of PHerc0332 for the eight passes (docs/unroll.md), drawn: b2 in D2 (z 3072 - 5120), b1 in D1 (5120 - 6144): data/v8/bN: box.txt, ct.u8, norm.npy, fit-*.u8 (ufsm, comparison only), and a coarse CT (x .8889, x .8) for the passes over 9.6 um, 64 voxels wider on each side"""
import sys, os, subprocess, numpy as np
from scipy.ndimage import zoom
UW = "tmp/uw-v.exe"; Z = "data/p0332.zarr/2"; U = np.loadtxt("data/umb/ref.txt"); rng = np.random.default_rng(int(sys.argv[1])); S = (768, 1152, 384)
def box(p, o, n, f): subprocess.run([os.path.abspath(UW), "box", p, *map(str, o), *map(str, n), f], check=True, stdout=subprocess.DEVNULL)
B3 = sys.argv[2:3] == ["b3"]   # vbox0332.py 71 b3: the confirming box for what is chosen on b2 / D2: anywhere outside D2 and off b1's z
for nm, a, b in ((("b3", 616, 8392),) if B3 else (("b2", 3072, 5120), ("b1", 5120, 6144))):
    while True:
        z = int(rng.uniform(a, b - S[0] + 1)) // 8 * 8; s = rng.choice([-1, 1]); r = int(rng.uniform(50, 500)); cy, cx = (np.interp(z + 384, U[:, 0], U[:, c]) for c in (1, 2)); y = int(cy + (r if s > 0 else -r - S[1])) // 8 * 8; x = int(cx - 192) // 8 * 8; q = z // 256 * 256
        if y < 64 or y + S[1] + 64 > 3941: continue
        if B3 and (z + S[0] > 3072 and z < 5120 or z + S[0] > 5288 and z < 6056): continue
        f = open(f"data/w0332/n{q}.uwn", "rb"); h = f.readline().split(); V = np.memmap(f"data/w0332/n{q}.uwn", np.uint8, "r", f.tell(), (int(h[2]), 4, int(h[4]), int(h[5])))[16, 2, y // 4:y // 4 + 288, x // 4:x // 4 + 96]; k = float((V > 127).mean()); print("#", nm, z, y, x, round(k, 2), flush=True)
        if k >= .6: break
    D = "data/v8/" + nm; os.makedirs(D, exist_ok=True); o = (z, y, x); open(D + "/box.txt", "w").write(" ".join(str(v) for p, n in zip(o, S) for v in (p, p + n)) + "\n" + " ".join(f"{np.interp(q, U[:, 0], U[:, c]):.2f}" for q in (z, z + S[0]) for c in (1, 2)) + "\n"); box(Z, o, S, D + "/ct.u8")
    for k in ("sp", "t1", "t2", "t3", "t4", "t5", "pc", "ps"):
        if os.path.isdir("data/fit0332/" + k): box("data/fit0332/" + k, [v // 2 for v in o], [v // 2 for v in S], f"{D}/fit-{k}.u8")
    N = []
    for q in range(z // 256 * 256, z + S[0], 256):
        f = open(f"data/w0332/n{q}.uwn", "rb"); h = f.readline().split(); V = np.memmap(f"data/w0332/n{q}.uwn", np.uint8, "r", f.tell(), (int(h[2]), 4, int(h[4]), int(h[5]))); i, j = max(0, (z - q) // 8), min(int(h[2]), (z + S[0] - q) // 8); N.append(np.array(V[i:j, :, y // 4:(y + S[1]) // 4, x // 4:(x + S[2]) // 4]))
    np.save(D + "/norm.npy", np.concatenate(N)); w = tuple(v + 128 for v in S); box(Z, [v - 64 for v in o], w, D + "/wide.u8"); C = np.fromfile(D + "/wide.u8", np.uint8).reshape(w).astype("f4")
    for nm2, f in (("c10.8", 9.6 / 10.8), ("c12", .8)): c = np.stack([np.interp(0, [0], [0]) for _ in range(0)]) if False else zoom(C, f, order=1, grid_mode=True, mode="nearest"); c.clip(0, 255).round().astype(np.uint8).tofile(f"{D}/{nm2}.u8"); print(nm2, *c.shape, flush=True)
    print(nm, open(D + "/box.txt").read(), np.load(D + "/norm.npy").shape, flush=True)
