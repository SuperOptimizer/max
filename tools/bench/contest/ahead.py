"""ahead.py KIT DIR NAME [LIST]: fetches the scan for a strip whose kit has not come yet, so that tools/onface.py finds it there. Run in movewatch.py's work folder.
DIR: what of the kit is known early: unroll.map, s.txt, s.centre.txt, strip.json (whole once its sums.txt is there and right; it is waited for). The pieces go to out/NAME/work/scan, where onface.py looks first; it asks for its own list all the same and fetches what lacks, so an early surface that changes later does no harm.
LIST: only these stretches ("0-9"); without it all, in the order in which they are computed. Stops when the disk has less than LEAVE GB free (without LEAVE: 120 bytes a node and 5 GB, what the strip needs beside its scan), or when all are there. SCANKEEP: a folder for the scan's coarser level too, which the last look reads whole; set it for movewatch.py as well."""
import sys, os, time, shutil, subprocess as sp, numpy as np
K, D, N = (os.path.abspath(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]); LIST = sys.argv[4] if len(sys.argv) > 4 else ""; E = os.environ; H = os.getcwd(); there = os.path.exists
while not (there(D + "/sums.txt") and sp.run(["sha256sum", "-c", "--quiet", "sums.txt"], cwd=D, stdout=sp.DEVNULL, stderr=sp.DEVNULL).returncode == 0): time.sleep(5)
P = f"ahead/{N}"; os.makedirs(P + "/map", exist_ok=True); os.path.lexists(P + "/map/unroll.map") and os.remove(P + "/map/unroll.map"); os.symlink(os.path.abspath(D + "/unroll.map"), P + "/map/unroll.map"); shutil.copy(D + "/s.centre.txt", P + "/centre-line-z-y-x.txt")
sp.run([sys.executable, K + "/tools/bench/fib/takemap.py", P, P + "/s"], check=True, stdout=open(P + "/get.log", "w"), stderr=sp.STDOUT)
for e in ("hold", "sure"): there(f"{P}/s.{e}.u8") and os.remove(f"{P}/s.{e}.u8")
os.environ["STRETCH"] = E.get("STRETCH", "14336"); sys.argv = ["movewatch.py", K, os.path.dirname(os.path.abspath(D))]; sys.path[:0] = [K + "/tools/bench/contest", K + "/tools"]
import movewatch as m; U, um = m.scan(os.path.basename(D)); os.environ["SCANDIR"] = f"{H}/out/{N}/work/scan"; os.makedirs(os.environ["SCANDIR"], exist_ok=True); sys.argv = ["onface.py", P + "/s", P + "/out", U, P + "/centre-line-z-y-x.txt"]
import onface as o, ct; LEAVE = float(E.get("LEAVE", (120. * o.h * o.w + 5e9) / 1e9)) * 1e9; L = [i for p in LIST.split(",") for i in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1) if i < len(o.K)] if LIST else range(len(o.K)); print(f"{N}: {o.h} x {o.w}, {len(o.K)} stretches; leaves {LEAVE / 1e9:.0f} GB free", flush=True)
for i in L:
    k = np.array(sorted(o.wanted(i)), "i8"); q = np.stack([k >> 40, k >> 20 & 1048575, k & 1048575], 1); g = 0
    for j in range(0, len(q), 6000):
        if shutil.disk_usage(H).free < LEAVE: print(time.strftime("%H:%M:%S", time.gmtime()), "the disk is as full as it may be, in stretch", i, flush=True); break
        with o.Line(): g += ct.get(U, o.CT, q[j:j + 6000], o.NET)[1]
    print(time.strftime("%H:%M:%S", time.gmtime()), f"stretch {i}: {len(q)} pieces, {g} fetched", flush=True)
if "SCANKEEP" in E:   # and the coarser level that the last look reads (geocheck.py scan), into the folder where it looks first
    from concurrent.futures import ThreadPoolExecutor; from scipy import ndimage as nd; sys.path.insert(0, K + "/tools/uw/geocheck"); import geocheck as G
    b, l = U.rsplit("/", 1); s = G.Scan(f"{b}/{int(l) + 1}", G.lib()); n = [-(-a // 128) for a in s.shape]; c = np.zeros(n, bool)
    for a in range(0, o.w, 2048): p = np.asarray(o.X[::2, a:a + 2048:2]).reshape(-1, 3); p = p[np.isfinite(p[:, 0])]; k = np.unique((p // 128).astype("i8") @ np.array([1 << 40, 1 << 20, 1])); k = np.stack([k >> 40, k >> 20 & 1048575, k & 1048575], 1); k = k[((k >= 0) & (k < n)).all(1)]; c[tuple(k.T)] = True   # (a cell is 2 voxels: one of the coarser level)
    near = nd.binary_dilation(c, np.ones((3, 3, 3))); ex = ThreadPoolExecutor(o.NET); print(time.strftime("%H:%M:%S", time.gmtime()), f"the coarser level: {int(near.sum())} pieces", flush=True)
    for z in range(n[0]):
        if near[z].any():
            with o.Line(): s.layer(z, [tuple(map(int, v)) for v in np.argwhere(near[z])], ex, True)
    print(time.strftime("%H:%M:%S", time.gmtime()), f"the coarser level is there, {s.got / 1e9:.1f} GB", flush=True)
print("all there", flush=True)
