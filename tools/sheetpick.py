"""sheetpick.py LABELS.zarr OUTDIR UM SEED [N (2)] [HOLDOUT.tsv]: N places of a label volume with whole letters, by chance: ink voxels are drawn (SEED) and the first N that pass are taken, no net and no picture seen.
A place is a box of 6 mm round the voxel; its sheet is the labels (ink and the written face's blank) near a surface fitted outwards from that voxel. It passes if they are one sheet (heights over a pixel spread by < 3 voxels in the median), labels cover
.4 of the middle 4 mm square, ink is .05 to .5 of them, and at least one piece of ink 1.2 to 5 mm high lies wholly inside the labelled patch (.9 of its rim; the unlabelled margin round ink counts as inside). A box touching the hold-out is passed over.
OUTDIR/boxes.txt gets z,y,x,d,h,w and the voxel, for valview.py (which then draws that sheet alone)."""
import json, os, sys
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
def sheet(l, s):   # the labelled voxels of the sheet through voxel s: a polynomial surface fitted from s outwards (degree 2, from 1.3 mm on 4), taking the labels within 6 voxels of it; the margins between ink and blank hold no label
    q = np.argwhere((l == 1) | (l == 255)); d = (q - s).astype("f4"); n = d[(d ** 2).sum(1) < 40 ** 2]; L, _ = nd.label((l == 1) | (l == 255), np.ones((3, 3, 3))); g = d[L[tuple(q.T)] == L[tuple(s)]]; g = g[(g ** 2).sum(1) < 40 ** 2]
    v = np.linalg.eigh(np.cov(g.T))[1][:, ::-1]; t = d @ v; r2 = (t[:, :2] ** 2).sum(1); on = (r2 < 40 ** 2) & (np.abs(t[:, 2]) < 6); R = int(l.shape[0] * .75)
    A = lambda t, D: np.stack([(t[:, 0] / 100) ** i * (t[:, 1] / 100) ** j for i in range(D + 1) for j in range(D + 1 - i)], 1)
    for r in range(56, R, 12):
        D = 2 if r < 140 else 4; f = np.flatnonzero(on); f = f[::max(1, len(f) // 40000)]; B = A(t[f], D); c = np.linalg.solve(B.T @ B + 1e-3 * len(f) * np.eye(B.shape[1]) * 1e-3, B.T @ t[f, 2]); m = np.flatnonzero(r2 < r * r); on[:] = False; on[m] = np.abs(t[m, 2] - A(t[m], D) @ c) < 6
    o = np.zeros(l.shape, bool); o[tuple(q[on].T)] = True; return o
if __name__ == "__main__":
    la, out, um, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); N = int(sys.argv[5]) if len(sys.argv) > 5 else 2; r = np.random.default_rng(seed)
    H = [list(map(int, x.split()[:6])) for x in open(sys.argv[6]) if x[0] != "#"] if len(sys.argv) > 6 else []
    c8 = la[:-5] + "-c8.zarr"; sh = json.load(open(c8 + "/.zarray"))["shape"]; full = json.load(open(la + "/.zarray"))["shape"]; c = read(c8, 0, 0, 0, *sh); I = np.argwhere(c == c.max()); del c; S = int(6000 / um) // 2 * 2; got = []; tried = 0
    while len(got) < N and tried < 150:
        tried += 1; p = I[r.integers(len(I))] * 8 + 4; lo = [int(min(max(v - S // 2, 0), f - S)) for v, f in zip(p, full)]
        if any(all(lo[i] < h[3 + i] and h[i] < lo[i] + S for i in range(3)) for h in H) or any(all(abs(lo[i] - g[i]) < S for i in range(3)) for g in got): continue
        l = read(la, *lo, S, S, S); k = p - lo; b = np.argwhere(l[tuple(slice(max(v - 8, 0), v + 8) for v in k)] == 255)
        if not len(b): continue
        k = b[len(b) // 2] + np.maximum(k - 8, 0); m = sheet(l, k); q = np.argwhere(m).astype("f4"); y = l[m] == 255
        if len(q) < 1e5: continue
        o = q.mean(0); w, v = np.linalg.eigh(np.cov((q - o)[::max(1, len(q) // 200000)].T)); t = (q - k) @ v[:, ::-1]; ij = np.floor(t[:, :2]).astype(int); z = ij.min(0); h, V = np.ptp(ij, 0) + 1; j = (ij[:, 0] - z[0]) * V + ij[:, 1] - z[1]
        n = np.bincount(j, minlength=h * V); a = np.bincount(j, t[:, 2], minlength=h * V) / np.maximum(n, 1); d = np.sqrt(np.maximum(np.bincount(j, t[:, 2] ** 2, minlength=h * V) / np.maximum(n, 1) - a * a, 0)); sp = np.median(d[n > 0])
        on = nd.binary_closing((n > 0).reshape(h, V), iterations=14); ink = nd.binary_closing((np.bincount(j, y, minlength=h * V) > 0).reshape(h, V), iterations=1); e = int(2000 / um); mid = tuple(slice(max(-u - e, 0), -u + e) for u in z); cov = on[mid].sum() / (2 * e) ** 2; sh_ = ink[on].mean()
        L, _ = nd.label(ink, np.ones((3, 3))); good = 0
        for i, s in enumerate(nd.find_objects(L), 1):
            hh = max(u.stop - u.start for u in s) * um / 1000
            if 1.2 <= hh <= 5: g = np.pad(L[s] == i, 3); rim = nd.binary_dilation(g, iterations=3) & ~g; O = np.pad(on, 3)[s[0].start:s[0].stop + 6, s[1].start:s[1].stop + 6]; good += O[rim].mean() > .9
        ok = sp < 3 and cov >= .4 and .05 <= sh_ <= .5 and good >= 1; print(tried, lo, f"spread {sp:.1f} cover {cov:.2f} ink {sh_:.2f} whole {good}", "TAKEN" if ok else "", flush=True)
        if ok: got.append(lo + [S] * 3 + [int(u) for u in k])
    os.makedirs(out, exist_ok=True); open(out + "/boxes.txt", "w", newline="\n").write("".join(",".join(map(str, g)) + "\n" for g in got))
