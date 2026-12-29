"""held96.py NPZDIR CUT NET=CKPT[,NET=CKPT..]: boxes that are held back, read as v3box.py check reads them: pairs of known cells (9.6 um, see over 31) 12, 32 and 64 cells apart along the axes, in the box's middle 128 cells; how often a net's difference is over half a turn off, in the better of the two signs. The net sees the box as cut96.py cut it anew (CUT/NAME), one window of 192 about the middle; its answer is read at the labels' own cells. CUBE as for cubejudge.py.
By box and scroll, and the mean of the scrolls; OUT=FILE.json keeps every box's figures."""
import glob, json, os, subprocess, sys, tempfile, numpy as np
from scipy.ndimage import map_coordinates
import cut96
A, S = {}, 192; F = sorted(glob.glob(sys.argv[1] + "/**/*.npz", recursive=True)); B = [(f, sys.argv[2] + "/" + os.path.basename(f)[:-4]) for f in F]; B = [(f, d) for f, d in B if os.path.exists(d + "/box.txt")]; print(len(B), "of", len(F), "boxes there")
for net in sys.argv[3].split(","):
    nm, ck = net.split("="); st = []
    with tempfile.TemporaryDirectory() as T:
        with open(T + "/stack.u8", "wb") as o:
            for f, d in B:
                h = cut96.head(open(d + "/box.txt").read()); N = int(h["n"][0]); s = (N - S) // 2 // 2 * 2; np.memmap(d + "/ct.u8", "u1", "r", shape=(N,) * 3)[s:s + S, s:s + S, s:s + S].tofile(o); st.append(h["at"] + s * h["st"])
        subprocess.run([os.environ["CUBE"], "tiles", ck, T + "/stack.u8", str(len(B) * S), str(S), str(S), T, "--side", str(S), "--overlap", "0", "--minfg", "0", *os.environ.get("CUBE_ARGS", "").split()], check=True, stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        for i, ((f, d), at) in enumerate(zip(B, st)):
            z = np.load(f); H = cut96.head(str(z["txt"])); q = 2 ** H["lv"]; c = z["ph"].shape[0]; w = slice(c // 2 - 64, c // 2 + 64); P = z["ph"][w, w, w]; ok = (P != -32768) & (z["see"][w, w, w] > 31); P = P / 512.; v = np.fromfile(f"{T}/t{i:07d}.bin", "<i2", 96 ** 3).reshape(96, 96, 96) / 2048.
            X = [(H["at"][a] + 4 * H["st"] * (np.arange(c // 2 - 64, c // 2 + 64) + .5) - at[a]) / (2 * q) - .5 for a in range(3)]; V = map_coordinates(v, np.stack(np.meshgrid(*X, indexing="ij")), order=1, mode="nearest"); o = []
            for g in (12, 32, 64):
                u = [0, 0, 0]
                for x in range(3): a, b = [slice(None)] * 3, [slice(None)] * 3; a[x], b[x] = slice(g, None), slice(0, -g); a, b = tuple(a), tuple(b); e = ok[a] & ok[b]; D1, D2 = (V[a] - V[b])[e], (P[a] - P[b])[e]; u[0] += int((abs(D1 - D2) > .5).sum()); u[1] += int((abs(D1 + D2) > .5).sum()); u[2] += int(e.sum())
                o.append((min(u[:2]) / max(u[2], 1), u[2]))
            A.setdefault(nm, {})[os.path.basename(d)] = dict(scroll=H["scroll"], wrong=[x for x, _ in o], pairs=[int(x) for _, x in o]); print(f"{os.path.basename(d)[:40]:40s} {H['scroll']:14s} {nm}", *(f"{g}: {x:.3f}" for g, (x, _) in zip((12, 32, 64), o)), flush=True)
for nm, R in A.items():
    for s in sorted({r["scroll"] for r in R.values()}): W = np.array([r["wrong"] for r in R.values() if r["scroll"] == s]); print(f"{nm} {s}: {len(W)} boxes, wrong 12, 32, 64 cells apart, %:", *(f"{100 * x:.1f} +- {100 * e:.1f}" for x, e in zip(W.mean(0), W.std(0) / max(len(W) - 1, 1) ** .5)))
if "OUT" in os.environ: json.dump(A, open(os.environ["OUT"], "w"))
