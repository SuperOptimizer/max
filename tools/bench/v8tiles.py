"""v8tiles.py BOX: the tiles of the eight passes over a box of vbox0332.py: BOX/{o0..o7,s0..s7,x1..x7}/ (x0 = s0). --plan prints the commands' settings. A pass: its magnification, overlap and shift; the box taken 64 voxels wider on each side"""
import sys, os, subprocess   # env ZARR: another scroll, ONLY: passes, by comma (p0 - p3: only so), RAW: the CT, the box 64 voxels wider each way, as raw u8, NET: other weights, TAG: before their passes' names
D = sys.argv[1]; B = [int(float(v)) for v in open(D + "/box.txt").read().split()[:6]]; o = B[::2]; n = [b - a for a, b in zip(B[::2], B[1::2])]; CK = os.environ.get("NET", "data/wsm3-enc.pt.zst"); TAG = os.environ.get("TAG", ""); J = []
SC = [6, 6.6, 7.2, 7.8, 8.4, 9.6, 10.8, 12]
def one(nm, um, k):   # k: the offset, 0 none; spread by odd steps of an eighth of the stride along each axis
    if os.environ.get("ONLY") and nm not in os.environ["ONLY"].split(","): return
    if um <= 9.6: side = int(round(um / 9.6 * 96)) * 2; ov = int(round(38 * side / 192 / 2)) * 2; src = [os.environ.get("ZARR", "data/p0332.zarr/2"), *[v + 128 for v in n]]; ex = ["--org", ",".join(str(v - 64) for v in o)] + (["--mag", side] if side < 192 else [])
    else: side = 192; ov = 38; f = f"{D}/c{um}.u8"; import numpy as np; from math import floor; w = [int(round((v + 128) * (9.6 / 10.8 if um == 10.8 else .8))) for v in n]; src = [f, *w]; ex = []; assert np.prod(w) == os.path.getsize(f), (w, os.path.getsize(f))
    if os.environ.get("RAW"): assert um <= 9.6; src[0] = os.environ["RAW"]; ex = ex[2:]
    st = side - ov; sh = [(k * m * st // 8) % st // 2 * 2 for m in (1, 3, 5)]; J.append((nm, um, side, ov, sh, [f"max/out/wsm.exe", "tiles", CK, *src, f"{D}/{nm}", *ex, "--overlap", ov] + (["--shift", ",".join(map(str, sh))] if k else [])))
ORD = [3, 5, 0, 7, 2, 4, 1, 6]   # (the order the curve takes the scales in: 1.23, 1, 1.6, .8, ...)
for i in range(8): one(f"o{i}", 6.4, i)
for i in range(8): one(f"s{i}", SC[ORD[i]], 0)
for i in range(1, 8): one(f"x{i}", SC[ORD[i]], i)
if os.environ.get("ONLY"):
    for i in range(4): one(f"p{i}", 9.6, i)   # (four grids at the scan's own size)
for nm, um, side, ov, sh, c in J:
    if TAG: c[c.index(f"{D}/{nm}")] = f"{D}/{TAG}{nm}"; nm = TAG + nm
    if "--plan" in sys.argv: print(nm, um, side, ov, sh); continue
    if os.path.exists(f"{D}/{nm}.done"): continue
    r = subprocess.run(["sh", "gpu.sh", *map(str, c)], capture_output=True, text=True); t = [l for l in (r.stdout + r.stderr).splitlines() if "wsm tiles" in l or "rror" in l or "wsm:" in l]; print(nm, um, side, ov, sh, r.returncode, *[l[:170] for l in t[-2:]], flush=True)
    if r.returncode: sys.exit(1)
    open(f"{D}/{nm}.txt", "w").write(f"{um} {side} {ov} {sh[0]} {sh[1]} {sh[2]}\n"); open(f"{D}/{nm}.done", "w")
