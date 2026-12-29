"""fresh.py PLACE.json: a place of a vctomo volume (PLACE: name, origin, size, um, vct "SCROLL/VOLUME.zarr"): our net, the published tracer, ends joined short and loose; on a rented machine made ready by setup.sh. Lines in the volume's own voxels: /root/out/NAME.npz, /root/jv/short/NAME.npz, /root/jv/loose/NAME.npz
CK: another net than the published one (a .nwc of `fibre train`); TAG: before out, jv, done- and the work folders, so that two nets' lines lie side by side; JOIN: short,loose (both)
KEEP: a folder: this net's answers stay there, packed (.7 GB a place), while 24 GB of the disk are free (/root/keep by itself for new- and mix- on PHerc0358). MIX: the net for clear ground, CK's answers (from KEEP if they lie there) only elsewhere, by /root/mask/NAME.npz (zones.py)"""
import sys, os, json, sqlite3, subprocess, time, atexit, fcntl, shutil, numpy as np
J = json.load(open(sys.argv[1])); N = J["name"]; o = np.array(J["origin"]); n = np.array(J["size"]); m = o - 16, n + 32; G = os.environ.get("TAG", ""); CK = os.environ.get("CK", "/root/afv2/checkpoint_final.pth"); JN = os.environ.get("JOIN", "short,loose").split(","); W = f"/root/box/{G}f-{N}"; M = f"/dev/shm/{G}f-{N}"; V = "/root/v/bin/python"; T = "/root/tree/tools/bench/fib"; t0 = time.time(); [os.makedirs(d, exist_ok=True) for d in (W, M, f"/root/{G}out", *[f"/root/{G}jv/{s}" for s in JN])]; [atexit.register(shutil.rmtree, d, True) for d in (W, M)]
env = dict(os.environ, NWC_MCC=open("/root/env.sh").read().split("=")[1].strip(), NWC_CACHE="/root/cache", NWC_TUNE="0", NWC_SEARCH="0", NWC_PREC="auto")
def run(*a, **k): r = subprocess.run([str(x) for x in a], capture_output=True, text=True, env={**env, **k}); (r.returncode and sys.exit(f"{a[:3]}: {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")); return r.stdout
lv = J["vct"].split("/")[-1]
while not os.path.exists(f"/root/vct/ready-{N}") and time.time() < t0 + 2700: time.sleep(2)   # (shards.py fetches)
run(V, "/root/tree/tools/ctget.py", "/root/vct", J["vct"], "0", ",".join(str(int(v)) for v in (*m[0], *(m[0] + m[1]))))
lk = open("/root/card.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)   # one place at a time from here to the net's end (5 GB of the card, seconds), and only with room in memory for it: all lanes fell once when it was full
def taken(): return sum(float(open(f"/dev/shm/{d}/need").read()) for d in os.listdir("/dev/shm") if os.path.exists(f"/dev/shm/{d}/need"))   # (the tracer's own files grow to twice the box and more; all else lies on the disk)
while taken() and taken() + 3. * np.prod(n) > .98 * shutil.disk_usage("/dev/shm").total: time.sleep(2)
open(f"{M}/need", "w").write(str(3. * np.prod(n)))
run("/root/tree/out/box", f"/root/vct/{lv}/0", *m[0], *m[1], f"{W}/ct"); t1 = time.time()
KP = os.environ.get("KEEP") or ("/root/keep" if G in ("new-", "mix-") and N[0] == "t" else None); MX = os.environ.get("MIX"); pk = f"{KP}/{N}.zst"
if MX and KP and os.path.exists(pk): run("zstd", "-q", "-d", "-f", pk, "-o", f"{W}/p")
else: run("/root/tree/out/fibre", "run", CK, f"{W}/ct", *n, f"{W}/p", "vh")
if KP and not MX and shutil.disk_usage("/root").free > 24e9: os.makedirs(KP, exist_ok=True); run("zstd", "-q", "-1", "-T4", "-f", f"{W}/p", "-o", pk + ".part"); os.replace(pk + ".part", pk)
if MX:
    run("/root/tree/out/fibre", "run", MX, f"{W}/ct", *n, f"{W}/q", "vh"); A, B = np.memmap(f"{W}/p", "u1", "r+", shape=(2, *n)), np.memmap(f"{W}/q", "u1", "r", shape=(2, *n)); z = np.load(f"/root/mask/{N}.npz"); K = np.unpackbits(z["m"])[:np.prod(z["n"])].reshape(z["n"]).astype("f4")
    def ax(L, k): x = (np.arange(L) + 12.5) / 8; i = np.minimum(x.astype(int), k - 2); return i, np.minimum(x - i, 1).astype("f4")   # (a cell's middle lies 3.5 voxels in, the box begins 16 voxels after the cells do)
    (iz, fz), (iy, fy), (ix, fx) = (ax(n[i], K.shape[i]) for i in range(3))
    for k in range(n[0]):
        c = K[iz[k]] * (1 - fz[k]) + K[iz[k] + 1] * fz[k]; c = c[iy] * (1 - fy)[:, None] + c[iy + 1] * fy[:, None]; c = c[:, ix] * (1 - fx) + c[:, ix + 1] * fx
        if c.any(): A[:, k] = np.rint(B[:, k] * c + A[:, k] * (1 - c)).astype("u1")
    A.flush(); del A, B; os.remove(f"{W}/q"); os.path.exists(pk) and os.remove(pk)
np.save(f"{W}/a.npy", np.fromfile(f"{W}/p", "u1").reshape(2, *n))
os.remove(f"{W}/p"); lk.close(); t2 = time.time()
run("/root/t/bin/python", "-m", "avf_spline_generator", "--predictions", f"{W}/a.npy", "--voxel-size-um", J["um"], "--output", f"{W}/a.afv", "--work-dir", f"{M}/w", "--threads", 4, PYTHONPATH=""); src = open(f"{T}/place.py").read(); exec(src[src.index("def lines(f):"):src.index('rep["lines"] = {}')]); p, off, fam = lines(f"{W}/a.afv"); np.savez_compressed(f"/root/{G}out/{N}.npz", pts=p, off=off, fam=fam)
for s in JN: run(V, f"{T}/join.py", f"/root/{G}out/{N}.npz", f"{W}/ct", ",".join(map(str, m[0])), ",".join(map(str, m[1])), f"/root/{G}jv/{s}/{N}.npz", JOINS=s)
print(G + N, "s: scan", round(t1 - t0), "net", round(t2 - t1), "lines and joins", round(time.time() - t2), flush=True); open(f"/root/{G}done-{N}", "w").close()
