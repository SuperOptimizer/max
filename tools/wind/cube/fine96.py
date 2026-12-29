"""fine96.py LIST OUTDIR [THREADS [FREE_GB]]: the labelled boxes of 9.6 um whose scan has 2.4 um: that scan at full resolution, from the volcomp mirror, chunk by chunk as it lies there, in the container of synth's src/boxpack.h: OUTDIR/NAME.fine
with one array `fine` (chunks of 128^3; a chunk the scan lacks has no bytes) and the text `off Z Y X` (the box's first voxel in it), `real SCAN`, `at`. Resumable. Waits while the disk has less than FREE_GB left"""
import json, os, shutil, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, "/root/spot/job/v/max/tools/atlas"); import ct
J = "/root/spot/job/"; L, OUT = sys.argv[1:3]; TH = int(sys.argv[3]) if len(sys.argv) > 3 else 8; FREE = float(sys.argv[4]) if len(sys.argv) > 4 else 3
os.makedirs(OUT, exist_ok=True); META = {}
def meta(s):
    if s not in META: META[s] = json.loads(ct.fetch(s + "/zarr.json"))
    return META[s]
def one(p):
    b = p.rstrip("/").split("/")[-1].removesuffix(".syn"); f = f"{OUT}/{b}.fine"
    if os.path.exists(f): return b, 0, 0
    if p.endswith(".syn"):
        with open(p if p[0] == "/" else J + p, "rb") as g: assert g.read(8) == b"synbox1\0"; n = struct.unpack("<q", g.read(8))[0]; g.read(8); t = g.read(n).decode()
    else: t = open((p if p[0] == "/" else J + p) + "/box.txt").read()
    d = {k: v for k, _, v in (x.partition(" ") for x in t.splitlines())}
    if " level 2" not in d.get("real", ""): return b, -1, 0
    while shutil.disk_usage(OUT).free < FREE * 1e9: time.sleep(5)
    scan = d["real"].split(" ")[0]; u = ct.ASH + scan.replace("/", "/volumes/", 1) + "/0"; m = meta(u); sh = m["shape"]
    n = m["codecs"][0]["configuration"]["chunk_shape"][0]; N = m["chunk_grid"]["configuration"]["chunk_shape"][0] // n; assert n == 128
    a = [int(v) for v in d["at"].split()]; e = [4 * int(v) for v in d["n"].split()]; lo = [v // n * n for v in a]; c = [-(-(a[i] + e[i]) // n) - lo[i] // n for i in range(3)]; size = [c[i] * n for i in range(3)]
    K = np.stack(np.meshgrid(*[np.arange(lo[i] // n, lo[i] // n + c[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3); S = {}
    for i, k in enumerate(map(tuple, K.tolist())):
        if all(k[j] * n < sh[j] for j in range(3)): S.setdefault(tuple(v // N for v in k), []).append((i, k))
    B = [b""] * len(K); by = 0
    for s, ks in S.items():
        w = u + "/c/%d/%d/%d" % s; x = ct.fetch(w, f"-{N ** 3 * 16 + 4}", N ** 3 * 16 + 4)
        if x is None: continue
        I = np.frombuffer(x[:-4], "<u8").reshape(N, N, N, 2); R = sorted((int(o), int(l), i) for i, k in ks for o, l in [I[tuple(v % N for v in k)]] if o != 2 ** 64 - 1); g = []; G = []
        for r in R:
            if g and r[0] - (g[-1][0] + g[-1][1]) < 1 << 15 and r[0] + r[1] - g[0][0] < 1 << 23: g.append(r)
            else: g = [r]; G.append(g)
        for g in G:
            q = ct.fetch(w, f"{g[0][0]}-{g[-1][0] + g[-1][1] - 1}", g[-1][0] + g[-1][1] - g[0][0]); by += len(q)
            for o, l, i in g: B[i] = q[o - g[0][0]:o - g[0][0] + l]
    tx = ("off %d %d %d\nat %d %d %d\nreal %s level 0\n" % (*[a[i] - lo[i] for i in range(3)], *lo, scan)).encode(); h = 24 + len(tx); ix = h + 48; at = ix + 8 * (len(B) + 1); E = np.concatenate([[at], at + np.cumsum([len(x) for x in B])]).astype("<i8")
    with open(f + ".t", "wb") as o:
        o.write(b"synbox1\0" + struct.pack("<qq", len(tx), 1) + tx + struct.pack("<8sii3qq", b"fine", DT, 1, *size, ix) + E.tobytes()); [o.write(x) for x in B]
    os.replace(f + ".t", f); return b, 1, by
DT = int(os.environ.get("VC_U8", "0")); assert struct.calcsize("<8sii3qq") == 48
P = [l.strip() for l in open(L) if l.strip() and l[0] not in "#s"]; t0 = time.time(); k = [0, 0]
with ThreadPoolExecutor(TH) as X:
    for b, r, by in X.map(one, P):
        k[0] += r == 1; k[1] += by
        if r == 1 and k[0] % 50 == 0: print(k[0], "fine views,", f"{k[1] / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)
print("done:", k[0], "fine views,", f"{k[1] / 1e9:.2f} GB in {time.time() - t0:.0f} s;", len(os.listdir(OUT)), "files")
