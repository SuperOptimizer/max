"""dense96.py: a turn on every sheet of a real box, by WSM v3 alone: dense96.py LIST OUT [--batch 24] [--part 0/1]: LIST: box folders (box.txt with `real`, ct.u8, m.u8). v3 reads nine windows of 192 a box (the middle and the eight corners; up to 240 voxels a side five); they are brought onto the middle one (sign, and the shift most cells ask for).
A cell is known where at least two windows reach, three quarters of them lie within .2 of a turn of their middle value, and papyrus is within 80 um. A box is left out if the windows do not fit (share of cells that follow the common shift, their mean, under FIT, .8 if not said) or if the grey does not follow (on the sheets less half way between, under half of the yardstick: LEAST).
OUT/NAME: ct.u8, m.u8 linked, ph.i16 (turn x 512, the middle whole turn taken off, -32768 unknown), see.u8, box.txt with a line `turns wsm-v3 nine windows`. OUT/log.tsv: every box, also the refused ones. WSM, WSMCK, NWC_*: the program and its weights"""
import os, re, subprocess, sys, shutil, time, numpy as np
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import binary_dilation, gaussian_filter as G
S = 192; H = 96; opt = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d; LEAST, FIT = float(os.environ.get("LEAST", 0)), float(os.environ.get("FIT", .8))
def head(d): t = open(d + "/box.txt").read(); return t, int(re.search(r"^n (\d+)", t, re.M)[1]), float(re.search(r"^um (\S+)", t, re.M)[1])
def corners(n):   # a box barely larger than a window: the middle and four corners, no two of them neighbours
    e = (n - S) // 2 * 2; m = (n - S) // 2 // 2 * 2; K = [(a, b, c) for a in (0, e) for b in (0, e) for c in (0, e)]; return [(m, m, m)] + (K if n > 240 else [k for k in K if sum(k) in (0, 2 * e)])
def label(a):
    d, T, i0, O = a; nm = d.strip("/").split("/")[-1]; t, n, um = head(d); h = n // 2; W = corners(n); acc = np.full((len(W), h, h, h), np.nan, "f4"); fit = []
    for j, o in enumerate(W):
        if not os.path.exists(f"{T}/t{i0 + j:07d}.bin"):   # an empty window: v3 writes nothing
            if j: continue
            return f"{nm}\t{re.search(r'^real ([^/ ]+)', t, re.M)[1]}\t0\t0\t0\t0\t\tout"
        v = np.fromfile(f"{T}/t{i0 + j:07d}.bin", "<i2", H ** 3).reshape(H, H, H) / np.float32(2048); s = tuple(slice(x // 2, x // 2 + H) for x in o)
        if j:
            r = acc[0][s]; k = np.isfinite(r); x, y = v[k][::7], r[k][::7]; sg = np.sign(np.mean((x - x.mean()) * (y - y.mean()))) or 1; e = y - sg * x; c = np.histogram(e, np.arange(e.min() - .1, e.max() + .2, .1)); m = c[1][c[0].argmax()] + .05; m = np.median(e[abs(e - m) < .25]); fit.append((abs(e - m) < .25).mean()); v = sg * v + m
        acc[j][s] = v
    A = np.sort(acc, 0); cnt = np.isfinite(acc).sum(0); med = np.nanmedian(acc, 0); near = (abs(acc - med) < .2).sum(0); ok = (cnt >= 2) & (near >= .75 * cnt); pap = np.fromfile(d + "/m.u8", "u1").reshape(h, h, h) & 1 > 0; ok &= binary_dilation(pap, iterations=max(int(round(80 / um / 2)), 1)); share, sp = ok.mean(), ok[pap].mean() if pap.any() else 0
    c = np.fromfile(d + "/ct.u8", "u1").reshape(n, n, n).astype("f4"); f = G(c, 1.); lo = G(c, 14.); g = ((f - lo) / np.sqrt(G((f - lo) ** 2, 14.) + 9))[:h * 2, :h * 2, :h * 2].reshape(h, 2, h, 2, h, 2).mean((1, 3, 5)); fr = med - np.rint(med); con = g[ok & (abs(fr) < .08)].mean() - g[ok & (abs(fr) > .42)].mean() if ok.sum() > 1000 else 0; old = ""
    if os.path.exists(d + "/ph.i16"):   # the labels that were there, pairs 32 voxels apart: how often the two are over half a turn off
        L = np.fromfile(d + "/ph.i16", "<i2").reshape(h, h, h) / 512.; q = ok & (L > -60) & (np.fromfile(d + "/see.u8", "u1").reshape(h, h, h) > 31); w = [0, 0, 0]
        for x in range(3): p, r = [slice(None)] * 3, [slice(None)] * 3; p[x], r[x] = slice(16, None), slice(0, -16); p, r = tuple(p), tuple(r); e = q[p] & q[r]; u, z = (med[p] - med[r])[e], (L[p] - L[r])[e]; w[0] += (abs(u - z) > .5).sum(); w[1] += (abs(u + z) > .5).sum(); w[2] += e.sum()
        old = f"{100 * min(w[:2]) / max(w[2], 1):.1f}"
    good = len(fit) > 1 and np.mean(fit) >= FIT and con >= LEAST and share > .1; r = f"{nm}\t{re.search(r'^real ([^/ ]+)', t, re.M)[1]}\t{np.mean(fit):.3f}\t{con:.3f}\t{share:.3f}\t{sp:.3f}\t{old}\t{'ok' if good else 'out'}"
    if good:
        q = O + "/" + nm; os.makedirs(q, exist_ok=True)
        for x in ("ct.u8", "m.u8"):
            if not os.path.exists(q + "/" + x): os.link(d + "/" + x, q + "/" + x)
        med -= np.rint(np.median(med[ok])); ok &= abs(med) < 60; np.where(ok, np.clip(np.nan_to_num(med) * 512, -32000, 32000), -32768).round().astype("<i2").tofile(q + "/ph.i16"); np.where(ok, np.clip(255 * near / np.maximum(cnt, 1), 0, 255), 0).astype("u1").tofile(q + "/see.u8"); open(q + "/box.txt", "w").write(re.sub(r"^place (\S+)", r"place \1 dense", t, flags=re.M).rstrip("\n") + f"\nturns wsm-v3 {len(W)} windows\n")
    return r
if __name__ == "__main__":
    L = open(sys.argv[1]).read().split(); O = sys.argv[2]; k, N = map(int, opt("--part", "0/1").split("/")); B = opt("--batch", 24); os.makedirs(O, exist_ok=True); lg = O + "/log.tsv"; done = {l.split("\t")[0] for l in open(lg)} if os.path.exists(lg) else set(); L = [d for i, d in enumerate(L) if i % N == k and d.strip("/").split("/")[-1] not in done]; t0 = time.time(); T0 = os.environ.get("SHM", O); n = 0
    P = Pool(opt("--workers", 6)); X = ThreadPoolExecutor(1); wait = []
    def stack(i):   # the next batch is laid out while v3 reads this one
        b = L[i:i + B]; T = f"{T0}/dense{k}-{i}"; shutil.rmtree(T, ignore_errors=True); os.makedirs(T); at = []; q = 0
        with open(T + "/s.u8", "wb") as o:
            for d in b:
                _, m, _ = head(d); c = np.fromfile(d + "/ct.u8", "u1").reshape(m, m, m); at.append(q)
                for z, y, x in corners(m): c[z:z + S, y:y + S, x:x + S].tofile(o); q += 1
        return b, T, at, q
    f = X.submit(stack, 0) if L else None
    for i in range(0, len(L), B):
        b, T, at, q = f.result(); f = X.submit(stack, i + B) if i + B < len(L) else None
        r = subprocess.run([os.environ["WSM"], "tiles", os.environ["WSMCK"], T + "/s.u8", str(q * S), str(S), str(S), T, "--side", str(S), "--overlap", "0", "--minfg", "0"], stdin=subprocess.DEVNULL, capture_output=True, text=True); os.remove(T + "/s.u8"); assert r.returncode == 0, r.stdout[-300:] + r.stderr[-500:]
        wait.append((T, P.map_async(label, [(d, T, at[j], O) for j, d in enumerate(b)])))
        while len(wait) > 2 or (wait and i + B >= len(L)):
            T, a = wait.pop(0)
            with open(lg, "a") as g: R = a.get(); g.write("\n".join(R) + "\n")
            shutil.rmtree(T); n += len(R); print(f"{n} of {len(L)} boxes, {time.time() - t0:.0f} s", flush=True)
