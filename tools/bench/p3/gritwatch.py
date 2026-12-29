"""gritwatch.py: beside whole9.py, on its machine: for each slab whose tiles are being made (w/ct.k; its scan in /dev/shm/FOLDER/ctK.u8, as whole9.py has it), the share of voxels over 170 in each block of 16 cells of the vote (32 voxels): home/K.grit.npy, u8 x 255. Grit in the core has .25 and over in .95 of its blocks, papyrus under .053 in .99 (one section of slab 0): over .15 a patch is not papyrus. The slab's last two blocks of height lie in the next slab (255: not read here).
gritwatch.py fetch RAWURL K ...: the same for slabs whose scan is gone, chunk by chunk from the public copy, on the scan's own blocks of 32 (the nearest one is taken)"""
import os, sys, time, urllib.request, urllib.error, numpy as np
from multiprocessing import Pool
SHM = os.environ.get("SHM", "/dev/shm/" + os.path.basename(os.getcwd())); T = {int(l.split()[0]): [int(v) for v in l.split()[1:]] for l in open("slabs.txt")}
def one(a):
    k, z = a; _, y, ny, x, nx = T[k]; c = np.memmap(f"{SHM}/ct{k}.u8", "u1", "r", shape=(710, ny, nx)); yi, xi = np.arange(0, ny, 32), np.arange(0, nx, 32); s = 0
    for q in range(z * 32, z * 32 + 32, 4): s = s + np.add.reduceat(np.add.reduceat(c[q] > 170, yi, 0, dtype="i4"), xi, 1)
    n = np.outer(np.diff(np.r_[yi, ny]), np.diff(np.r_[xi, nx])) * 8; return np.rint(s / n * 255).astype("u1")
def chunk(k):   # one chunk of 128: share over 170 in its 4 x 4 x 4 blocks
    for _ in range(8):
        try: b = urllib.request.urlopen(f"{sys.argv[2]}/{k[0]}/{k[1]}/{k[2]}", timeout=90).read(); break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return k, None
        except OSError: time.sleep(1)
    else: raise SystemExit(f"chunk {k}")
    return k, np.rint((np.frombuffer(b, "u1").reshape(4, 32, 4, 32, 4, 32) > 170).mean((1, 3, 5)) * 255).astype("u1")
if __name__ == "__main__" and sys.argv[1:2] == ["fetch"]:
    for k in map(int, sys.argv[3:]):
        z0, y, ny, x, nx = T[k]; z0 = 11944 + 616 * k; lo = np.array([z0, y, x]); hi = lo + [744, ny, nx]; a, b = lo // 128, (hi - 1) // 128 + 1; g = np.zeros((b - a) * 4, "u1"); t = time.time()
        with Pool(32) as p:
            for c, v in p.imap_unordered(chunk, [(i, j, l) for i in range(a[0], b[0]) for j in range(a[1], b[1]) for l in range(a[2], b[2])], 8):
                if v is not None: s = (np.array(c) - a) * 4; g[s[0]:s[0] + 4, s[1]:s[1] + 4, s[2]:s[2] + 4] = v
        i = [np.minimum((np.arange(0, h - l, 32) + 16 + l) // 32 - q * 4, n - 1) for l, h, q, n in zip(lo, hi, a, g.shape)]; g = g[np.ix_(*i)]; np.save(f"home/{k}.grit.npy", g); print(k, g.shape, "over .15:", (g > 38).mean().round(4), f"{time.time() - t:.0f} s", flush=True)
    raise SystemExit
if __name__ == "__main__":
    while not os.path.exists("w/STOPG"):
        try: k = int(open("w/ct.k").read())
        except (OSError, ValueError): k = None
        if k is not None and not os.path.exists(f"home/{k}.grit.npy"):
            with Pool(8) as p: g = np.stack(p.map(one, [(k, z) for z in range(22)]))
            if os.path.exists("w/ct.k") and open("w/ct.k").read().strip() == str(k): np.save(f"home/{k}.grit.npy", np.concatenate([g, np.full((2,) + g.shape[1:], 255, "u1")])); print(k, g.shape, "over .15:", (g > 38).mean().round(4), flush=True)
        time.sleep(4)   # every 30 s it missed a thin last slab, over in 80 s, and run.sh takes none home without its grit (PHerc0306B -23, 2026-12-28)
