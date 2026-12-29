"""nets.py PLACES OUT NAME=PROFILE:CKPT ... [--shifts -6,-3,0,3,6] [--rev] (on the rented machine, /root/env.sh sourced): nwc's inksdk on the rendered layers of each place, both layer orders, the central layers moved by
each shift: OUT/NAME/{net}.npz, forward and reverse u8 [shifts][h][w] and the corner y0, x0 of the part read (the labels' box and 256 pixels round it). NAME canonical reads fine.npy, unshifted, forward along +n and -n. --rev: the reverse order alone."""
import glob, os, subprocess, sys, time
import numpy as np
a = [v for v in sys.argv[1:] if v != '--rev']; REV = '--rev' in sys.argv; SH = [int(v) for v in a[a.index("--shifts") + 1].split(",")] if "--shifts" in a else [-6, -3, 0, 3, 6]; a = a[:a.index("--shifts")] if "--shifts" in a else a; I, O = a[:2]; X = "/root/nwc/build/examples/inksdk"; T = f"/dev/shm/v{os.getpid()}"; os.makedirs(T, exist_ok=True)
def run(prof, ck, V, both):
    V.tofile(T + "/v.u8"); r = subprocess.run([X, "run", prof, "--ckpt", ck, "--vol", T + "/v.u8", *map(str, V.shape), "--out", T, *(["--dir", "r" if REV else "b"] if both else [])], capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stdout[-1500:] + r.stderr[-1500:])
    ok = np.fromfile(T + "/valid.u8", np.uint8).reshape(V.shape[1:]) > 0; g = lambda n: np.where(ok, np.clip(np.rint(1 + 254 * np.fromfile(f"{T}/{n}.f32", np.float32).reshape(V.shape[1:])), 1, 255), 0).astype(np.uint8); return (np.zeros((1, 1), np.uint8) if REV and both else g("forward"), g("reverse") if both else None)
for s in a[2:]:
    n, r = s.split("="); prof, ck = r.split(":")
    for f in sorted(glob.glob(I + "/*.npz")):
        p = os.path.basename(f)[:-4]; o = f"{O}/{p}/{n}.npz"; t = time.time()
        if os.path.exists(o): continue
        if n == "canonical":
            if not os.path.exists(f"{O}/{p}/fine.ok"): continue
            v = np.load(f"{O}/{p}/fine.npy", mmap_mode="r"); F, _ = run(prof, ck, np.ascontiguousarray(v[16:78]), 0); R, _ = run(prof, ck, np.ascontiguousarray(v[77:15:-1]), 0); np.savez_compressed(o, forward=F[None], reverse=R[None], shifts=[0], y0=0, x0=0)
        else:
            v = np.load(f"{O}/{p}/native.npy", mmap_mode="r"); L = np.load(f)["lab"]; y0, x0 = np.maximum(L[:, :2].min(0) - 256, 0); y1, x1 = np.minimum(L[:, :2].max(0) + 257, v.shape[1:]); y1, x1 = max(y1, min(y0 + 384, v.shape[1])), max(x1, min(x0 + 384, v.shape[2])); F, R = zip(*(run(prof, ck, np.ascontiguousarray(v[len(v) // 2 + k - 8:len(v) // 2 + k + 9, y0:y1, x0:x1]), 1) for k in SH)); np.savez_compressed(o, forward=np.stack(F), reverse=np.stack(R), shifts=SH, y0=y0, x0=x0)
        print(n, p, "%.0f s" % (time.time() - t), flush=True)
