"""dirjudge.py NAME UM REF[+REF..] CAND.. : does a net find strokes that run along the turn better than those that run along the scroll's axis? Every map is FILE.npz@KEY on one flat grid (rows: the scroll's axis, columns: the turn; 0 unknown, else 1 + 254 p); several REFs joined by + are averaged.
The reference's ink is its strongest SHARE (.1; env) of the grid, its blank the lower half of it, .3 mm and more from ink. A pixel of ink belongs to the direction in which its stroke runs on longest (24 directions), if it is LONG (1.8) times as long there as it is wide across; else it is a spot, a crossing or a broad patch. Turn: within 30 degrees of the columns' direction; axis: within 30 of the rows'; slant: the rest.
Of every candidate: its share of each kind's pixels found where it marks 2, 5 and 10 % of the blank; the difference axis less turn with an error from drawing squares of 4.8 mm afresh. With --at also the shift (pixels) at which the candidate is most like the reference round each kind"""
import sys, os, numpy as np
from scipy import ndimage as nd
def get(s):
    v = 0; k = True
    for q in s.split("+"): f, key = q.split("@"); a = np.load(f)[key].astype("f4"); k = k & (a > 0); v = v + (a - 1) / 254
    return np.where(k, v / (s.count("+") + 1), np.nan)
def kinds(ink, px, long=float(os.environ.get("LONG", 1.8))):
    """1 turn, 2 axis, 3 slant, 4 none, of the ink's pixels; the runs through every pixel in 24 directions"""
    p = np.pad(ink, 1); y, x = np.nonzero(p); A = np.arange(24) * np.pi / 24; R = np.zeros((24, len(y)), "f4"); m = int(4 / px)
    for i, a in enumerate(A):
        for s in (1, -1):
            on = np.ones(len(y), bool); n = np.zeros(len(y), "f4")
            for k in range(1, 2 * m):
                yy = np.rint(y + s * k / 2 * np.sin(a)).astype(int).clip(0, p.shape[0] - 1); xx = np.rint(x + s * k / 2 * np.cos(a)).astype(int).clip(0, p.shape[1] - 1); on &= p[yy, xx]
                if not on.any(): break
                n += on / 2
            R[i] += n
    b = R.argmax(0); L = R[b, np.arange(len(y))]; W = R[(b + 12) % 24, np.arange(len(y))]; d = b * 7.5; t = np.minimum(d, 180 - d); c = np.where((L + 1) < long * (W + 1), 4, np.where(t <= 30, 1, np.where(t >= 60, 2, 3))); O = np.zeros(ink.shape, "u1"); O[y - 1, x - 1] = c; return O, (L * px, W * px, c)
if __name__ == "__main__":
    name, um = sys.argv[1], float(sys.argv[2]); at = "--at" in sys.argv; av = [a for a in sys.argv[3:] if a != "--at"]; px = um / 1000; T = get(av[0]); INK, LOW = np.nanquantile(T, [1 - float(os.environ.get("SHARE", .1)), .5]); C = {(a.split("=")[0] if "=" in a else a): get(a.split("=")[-1]) for a in av[1:]}; ok = np.isfinite(T)
    for v in C.values(): ok &= np.isfinite(v)
    ink = np.nan_to_num(T) >= INK; far = nd.distance_transform_edt(~ink) * px > .3; bl = ok & far & (T <= LOW); O, (L, W, c) = kinds(ink, px); K = {"turn": O == 1, "slant": O == 3, "axis": O == 2, "none": O == 4}; q = int(4.8 / px); h, w = T.shape; tile = (np.arange(h)[:, None] // q) * (w // q + 1) + np.arange(w)[None] // q; nt = tile.max() + 1; rg = np.random.default_rng(0); D = np.array([np.bincount(rg.integers(0, nt, nt), minlength=nt) for _ in range(400)] + [np.ones(nt, int)], float)
    print(f"{name}: ink over {INK:.2f}, blank to {LOW:.2f}; ink {(ink & ok).sum() * px ** 2 / 100:.2f} cm2, blank {bl.sum() * px ** 2 / 100:.2f}; of the ink's area: " + ", ".join(f"{k} {(v & ok).sum() / (ink & ok).sum():.2f} (wide {np.median(W[c == i]) if (c == i).any() else 0:.2f} mm)" for (k, v), i in zip(K.items(), (1, 3, 2, 4))))
    print("   reference's mean: " + ", ".join(f"{k} {T[v & ok].mean():.3f}" for k, v in K.items()))
    for n, v in C.items():
        s = ""
        for f in (.02, .05, .1):
            th = np.quantile(v[bl], 1 - f); H = {k: (np.bincount(tile[m & ok], (v[m & ok] > th).astype(float), nt), np.bincount(tile[m & ok], minlength=nt)) for k, m in K.items()}; r = {k: (D @ a) / np.maximum(D @ b, 1) for k, (a, b) in H.items()}; d = r["axis"] - r["turn"]; e = (D @ (H["axis"][0] + H["slant"][0])) / np.maximum(D @ (H["axis"][1] + H["slant"][1]), 1) - r["turn"]; s += f" | {f * 100:.0f} %: turn {r['turn'][-1]:.3f} slant {r['slant'][-1]:.3f} axis {r['axis'][-1]:.3f} none {r['none'][-1]:.3f}; axis less turn {d[-1]:+.3f} +- {d[:-1].std():.3f}, both not along the turn less turn {e[-1]:+.3f} +- {e[:-1].std():.3f}"
        print(f"   {n:12s}" + s)
        if at:
            z = nd.gaussian_filter(np.where(ok, v, 0), 1); t = nd.gaussian_filter(ink.astype("f4"), 1); s = ""
            for k in ("turn", "axis"):
                m = nd.binary_dilation(K[k], iterations=int(.4 / px)) & ok; m[:12] = m[-12:] = False; m[:, :12] = m[:, -12:] = False; y, x = np.nonzero(m); B = max((np.corrcoef(t[y, x], z[y + a, x + b])[0, 1], a, b) for a in range(-10, 11) for b in range(-10, 11)); s += f"  round {k}: best r {B[0]:.3f} at {B[1]} down, {B[2]} along ({np.corrcoef(t[y, x], z[y, x])[0, 1]:.3f} in place)"
            print("              " + s)
