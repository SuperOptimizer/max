"""countcmp.py: PHerc0332's 24 blind counts (counts.tsv, written first) against the turns along the same 300-voxel lines: the published field, uw field, uw sheets base and with the second grid's witness, the ufsm density"""
import os; import numpy as np, json, subprocess, sys
A = np.load("tmp/cnt/key.npz")["A"]; C = [l.split() for l in open("tmp/cnt/counts.tsv") if l[0] != "#"]; b, lo, hi = np.array([[float(x) for x in c[1:4]] for c in C]).T; cl = np.array([c[4] for c in C]); clear = A[:, 4] > 0
F = dict(a.split("=") for a in sys.argv[1:]); T = {}; TAU = 2 * np.pi
for k, f in F.items():
    M = np.load(f, mmap_mode="r"); t = []
    for z, r, th, _, _ in A:
        L = np.array(M[int(round((z - 616) / 8)), int(round(th % TAU / TAU * 1024)) % 1024]); x = np.interp([r, r + 300], 3. * np.arange(601), np.where(np.isfinite(L), L, np.nan), right=np.nan); t.append(abs(x[1] - x[0]))
    T[k] = np.array(t)
U = np.loadtxt("data/umb/ref.txt"); D = []; sh = json.load(open("data/fit0332/sp/zarr.json"))["shape"]; c_ = {}
for z, r, th, _, _ in A:
    if z not in c_:
        P = {}
        for k in ("sp", "t1", "t2", "t5"): subprocess.run([os.path.expanduser("~/wsm/tmp/uw-f.exe"), "box", "data/fit0332/" + k, str(int(z) // 2), "0", "0", "1", str(sh[1]), str(sh[2]), "tmp/cc.box"], check=True, stdout=subprocess.DEVNULL); P[k] = np.fromfile("tmp/cc.box", np.uint8).reshape(sh[1:])
        c_[z] = P
    P = c_[z]; cy, cx = (np.interp(z, U[:, 0], U[:, k]) for k in (1, 2)); R = r + np.arange(300); s, c = np.sin(th), np.cos(th); y, x = np.rint((cy + R * s) / 2).astype(int), np.rint((cx + R * c) / 2).astype(int); g = lambda k: P[k][y, x] / 255.
    D.append((np.where(P["sp"][y, x] > 0, 4 / np.maximum(P["sp"][y, x], 1.), 0) * np.sqrt(np.clip(s * s * g("t1") + c * c * g("t2") + 2 * s * c * (g("t5") - .5), 0, 1))).sum())
T["ufsm"] = np.array(D); print("cut class ufsm-clear r | count low high | " + " ".join(T))
for i in range(24): print(i + 1, cl[i], int(clear[i]), f"{A[i, 1]:.0f} | {b[i]:.0f} {lo[i]:.0f} {hi[i]:.0f} |", " ".join(f"{T[k][i]:.1f}" for k in T))
for n, m in (("all", cl != "x"), ("countable or partly", cl != "n"), ("ufsm clear", clear & (cl != "n")), ("ufsm unclear", ~clear & (cl != "n"))):
    print(n, int(m.sum()), "| mean count %.1f |" % b[m].mean(), "; ".join(f"{k}: mean {np.nanmean(T[k][m]):.1f}, of the count {np.nansum(T[k][m]) / b[m & np.isfinite(T[k])].sum():.2f}, inside low-high {np.nanmean((T[k][m] >= lo[m]) & (T[k][m] <= hi[m])):.2f}" for k in T))
