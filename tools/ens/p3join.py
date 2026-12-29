"""p3join.py URL WORK LABDIR SCAN.zarr UM HOLD..: Paris 3's label volumes (one tar a box, on the scan's level 2) as they appear in a public folder: each against its .sha256, unpacked into LABDIR, blanked in the held-out turns (holdout.py), then its windows:
the box and a margin of 520 voxels tiled once by cubes of 2.46 mm from a place drawn by lot, those with 1,500 known face voxels or more -> WORK/BOX.lst in the trainer's form (WORK/BOX.n: how many each holds), WORK/got.tsv. Ends when WORK/stop is there"""
import hashlib, os, re, subprocess, sys, time, urllib.request as u, zlib
import numpy as np
from numcodecs import Zstd
U, W, L, S = sys.argv[1:5]; UM = float(sys.argv[5]); HOLD = sys.argv[6:]; H = os.path.dirname(os.path.abspath(__file__)); B = 128; SIDE = 1168; G = W + "/got.tsv"
g = lambda x: u.urlopen(u.Request(U + x, headers={"User-Agent": "curl/8"}), timeout=60)
import json; SH = json.load(open(S + "/0/" + ("zarr.json" if os.path.exists(S + "/0/zarr.json") else ".zarray")))["shape"]
def windows(z, n):
    C = {}   # (known face voxels by cells of 32^3)
    for c in os.listdir(z):
        if c[0] == ".": continue
        v = np.frombuffer(Zstd().decode(open(f"{z}/{c}", "rb").read()), np.uint8).reshape(4, 32, 4, 32, 4, 32); s = ((v > 0) & (v != 2)).sum((1, 3, 5)); k = [int(i) * 4 for i in c.split(".")]
        for i in np.argwhere(s): C[tuple(int(a + b) for a, b in zip(k, i))] = int(s[tuple(i)])
    r = np.random.default_rng(zlib.crc32(n.encode())); o = r.integers(0, 8, 3); T = {}
    for k, s in C.items(): w = tuple((np.array(k) + o) // 8); T[w] = T.get(w, 0) + s
    out = []; q = set(); num = []
    for w, s in sorted(T.items()):
        if s < 1500: continue
        a = np.round((np.array(w) * 8 - o + 4) * 32 * 4 - SIDE / 2).astype(int) // 2 * 2
        if (a < 32).any() or any(a[i] + SIDE + 32 > SH[i] for i in range(3)): continue
        num.append(s); out.append("%d %d %d %d %s/0 - %g %s 0.25 0 0 -0.375 0 0.25 0 -0.375 0 0 0.25 -0.375\n" % (*a, SIDE, S, UM, z)); lo, hi = (a - 32) // B, (a + SIDE + 31) // B; q |= {(x, y, t) for x in range(lo[0], hi[0] + 1) for y in range(lo[1], hi[1] + 1) for t in range(lo[2], hi[2] + 1)}
    return out, q, num, sum(C.values())
os.makedirs(L, exist_ok=True); os.makedirs(W, exist_ok=True); got = {l.split("\t")[0] for l in open(G)} if os.path.exists(G) else set()
while True:
    try:
        N = sorted(set(re.findall(r'href="([^"/?]+)"', g("").read().decode())))
        for n in N:
            if not n.endswith(".tar") or n in got or n + ".sha256" not in N: continue
            h0 = re.findall(r"[0-9a-f]{64}", g(n + ".sha256").read().decode())[0]; h = hashlib.sha256(); r = g(n); t = f"{W}/{n}.t"
            with open(t, "wb") as f:
                while b := r.read(1 << 20): h.update(b); f.write(b)
            if h.hexdigest() != h0: print(n, "other hash, again later", flush=True); os.remove(t); continue
            subprocess.run(["tar", "xf", t, "-C", L, "--no-same-owner"], check=True); os.remove(t); z = f"{L}/{n[:-4]}.zarr"; b = subprocess.run([sys.executable, H + "/holdout.py", z, "2", *HOLD], capture_output=True, text=True)
            if b.returncode: print("P3FAILED holdout", n, (b.stdout + b.stderr)[-300:], flush=True); sys.exit(1)
            w, q, c, s = windows(z, n); open(f"{W}/{n[:-4]}.lst", "w").writelines(w); open(f"{W}/{n[:-4]}.n", "w").writelines("%d\n" % v for v in c); got.add(n); open(G, "a").write(f"{n}\t{h0}\t{len(w)}\t{len(q)}\t{s}\n")
            print(time.strftime("%H:%M", time.gmtime()), n, "%d windows, %d chunks, %.1f M face voxels;" % (len(w), len(q), s / 1e6), b.stdout.strip()[-160:], flush=True)
    except Exception as e: print("again:", str(e)[:200], flush=True)
    if os.path.exists(W + "/stop"): break
    time.sleep(120)
print("P3GETDONE", len(got))
