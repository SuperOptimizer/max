"""fill.py fill BOX OUT [--shift SOURCE=S,..] | profile BOX .. | draw OUT.png BOX [BOX2] | test
A box of the stream with the turns filled in between two neighbouring sheets that are both known. In our boxes a turn is known only within .2 of a whole one, so the trainer's sheet lines have no valley beside them and nothing says where one layer ends.
fill: a cell is filled where the nearest known cells on its two sides belong to the whole turns k and k + 1, and where the way from the one to the other is that of a single sheet: between .6 and 1.8 times as steep as the known cells round it are themselves (a missing sheet makes it half as steep). The turn there runs evenly (Laplace's equation, the known cells held). Elsewhere it stays unknown.
--shift: a source's whole turns moved by so much, one number a source; the turns' differences stay as they are.
profile: the scan's own grey across the sheet, by twentieths of a turn, over the filled boxes given, and where the densest place lies (the first wave of the profile): with its sign turned that is the source's shift. Written beside: whether turns grow outward."""
import json, os, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
REACH = 14
def slopes(T, on):   # the turns a cell along each axis where both neighbours are known, and where
    g, n = [], []
    for x in range(3): d = np.zeros(T.shape, "f4"); k = np.zeros(T.shape, bool); c = [slice(None)] * 3; a, b = list(c), list(c); c[x], a[x], b[x] = slice(1, -1), slice(2, None), slice(0, -2); k[tuple(c)] = on[tuple(a)] & on[tuple(b)] & on[tuple(c)]; d[tuple(c)] = (T[tuple(a)] - T[tuple(b)]) / 2; g.append(np.where(k, d, 0)); n.append(k)
    return np.sqrt(sum(q * q for q in g)), n[0] & n[1] & n[2]
def fill(T, known, it=70):   # T: turns, known: where they hold
    un = ~known; lo = np.where(known, T, np.inf).astype("f4"); hi = np.where(known, T, -np.inf).astype("f4"); gap = np.zeros(T.shape, bool); k0 = np.zeros(T.shape, "f4"); left = un.copy()
    for r in range(REACH):   # one cell further each time: the first two sheets met decide
        lo, hi = minimum_filter(lo, 3, mode="constant", cval=np.inf), maximum_filter(hi, 3, mode="constant", cval=-np.inf); met = left & np.isfinite(lo) & np.isfinite(hi); d = np.zeros(T.shape, "f4"); d[met] = np.rint(hi[met]) - np.rint(lo[met]); new = d == 1; gap |= new; k0[new] = np.rint(lo[new]); left &= d == 0
    F = np.where(known, T, np.where(gap, k0 + .5, 0)).astype("f4"); at = np.flatnonzero(gap); sh = T.shape; P, U = np.pad(F, 1), np.pad((known | gap).astype("f4"), 1); ps = P.shape; pt = [ps[1] * ps[2], ps[2], 1]; z, y, x = np.unravel_index(at, sh); i = (z + 1) * pt[0] + (y + 1) * pt[1] + x + 1; P, U = P.ravel(), U.ravel(); of = [s * o for o in pt for s in (1, -1)]; red = [i[(z + y + x) % 2 == c] for c in (0, 1)]; w = [np.maximum(sum(U[j + o] for o in of), 1e-6) for j in red]
    for _ in range(it):   # red and black cells in turn, a little beyond the mean each time
        for j, q in zip(red, w): P[j] += 1.6 * (sum(P[j + o] * U[j + o] for o in of) / q - P[j])
    F = P.reshape(ps)[1:-1, 1:-1, 1:-1].copy(); s0, n0 = slopes(np.where(known, T, 0), known); W = gaussian_filter(n0.astype("f4"), 8); typ = gaussian_filter(np.where(n0, s0, 0), 8) / np.maximum(W, 1e-6); s1, _ = slopes(F, known | gap); s1 = gaussian_filter(np.where(gap, s1, 0), 1.5) / np.maximum(gaussian_filter(gap.astype("f4"), 1.5), 1e-6)
    ok = gap & (F > k0 - .05) & (F < k0 + 1.05) & (W > .002) & (s1 > .6 * typ) & (s1 < 1.8 * typ); return np.where(known, T, np.where(ok, F, np.nan)).astype("f4"), ok, gap
def head(b): t = dict(l.split(" ", 1) for l in open(b + "/box.txt").read().splitlines() if " " in l); return t, int(t["n"].split()[0]), int(t["n"].split()[0]) // int(t["cell"])
def grey(b, n, m): return np.stack([np.asarray(p).reshape(4, m, 4, m, 4).mean((0, 2, 4), dtype="f4") for p in np.memmap(b + "/ct.u8", "u1", "r", shape=(m, 4, n, n))])
def make(b, out, shift):
    t, n, m = head(b); T = np.fromfile(b + "/ph.f32", "<f4").reshape(m, m, m); se = np.fromfile(b + "/see.u8", "u1").reshape(m, m, m); known = np.isfinite(T) & (se > 0); T = np.where(known, T, 0); t0 = time.time(); F, ok, gap = fill(T, known); pap = np.fromfile(b + "/m.u8", "u1").reshape(m, m, m) & 1 > 0; src = t["place"].split()[0]; F = F + np.float32(shift.get(src, 0))
    os.makedirs(out + ".part"); [os.link(f"{b}/{f}", f"{out}.part/{f}") for f in os.listdir(b) if f not in ("ph.f32", "see.u8", "T.f32")]; F.astype("<f4").tofile(out + ".part/ph.f32"); np.where(ok, 255, se).astype("u1").tofile(out + ".part/see.u8"); os.link(out + ".part/ph.f32", out + ".part/T.f32"); os.rename(out + ".part", out)
    print(f"{os.path.basename(b)}: of the papyrus labelled {known[pap].mean():.2f}, filled {ok[pap].mean():.2f} more, together {(known | ok)[pap].mean():.2f}; left blank between two sheets for its slope or a place out of order {(gap & ~ok)[pap].mean():.3f}; lines moved {shift.get(src, 0):+.2f}; {time.time() - t0:.0f} s", flush=True)
def profile(B):
    A = {}
    for b in B:
        t, n, m = head(b); T = np.fromfile(b + "/ph.f32", "<f4").reshape(m, m, m); c = grey(b, n, m); k = np.isfinite(T) & (c >= 1); q = ((T[k] % 1) * 20).astype(int).clip(0, 19); N = np.bincount(q, minlength=20); h = np.bincount(q, c[k], 20) / np.maximum(N, 1); ok = N > 2000; z = ((h - h.mean()) * np.exp(2j * np.pi * (np.arange(20) + .5) / 20)).sum() if ok.all() else np.nan; A.setdefault(t["place"].split()[0], []).append((h, z)); print(f"  {os.path.basename(b):18s} densest at {np.angle(z) / 2 / np.pi:+.2f} of a turn, wave {abs(z) / 10:.1f} of a mean grey of {h.mean():.0f}")
    for s, v in A.items():
        h = np.mean([x[0] - x[0].mean() for x in v], 0); z = np.array([x[1] for x in v]); z = z[np.isfinite(z)]; r = np.random.default_rng(1); a = np.angle(z.sum()) / 2 / np.pi; e = [(np.angle(z[r.integers(0, len(z), len(z))].sum()) / 2 / np.pi - a + .5) % 1 - .5 for _ in range(500)]; print(f"{s}: {len(v)} boxes, densest at {a:+.3f} +- {np.std(e):.3f} of a turn; grey from -.5 to .5:", *(f"{x:+.1f}" for x in np.roll(h, 10)))
def draw(out, *B):   # a cut through the middle: the scan, and on it the phase, blue at a whole turn over white to red half a turn on, nothing where no turn is known; whole turns as black lines
    from PIL import Image
    I = []
    for b in B:
        t, n, m = head(b); T = np.memmap(b + "/ph.f32", "<f4", "r", shape=(m, m, m)); z = m // 2; s = slice(n // 2 - 256, n // 2 + 256); g = np.array(np.memmap(b + "/ct.u8", "u1", "r", shape=(n, n, n))[z * 4 + 2][s, s]).astype(float); lo, hi = np.percentile(g[g > 0], (1, 99.7)); g = np.clip((g - lo) / (hi - lo), 0, 1); p = np.array(T[z])[m // 2 - 64:m // 2 + 64, m // 2 - 64:m // 2 + 64].repeat(4, 0).repeat(4, 1); d = np.abs(p - np.rint(p)) * 2; c = np.stack([np.interp(d, [0, .5, 1], v) for v in ([.1, 1, 1], [.4, 1, .2], [1, 1, .1])], -1); k = np.isfinite(p)[..., None]; G = np.stack([g] * 3, -1); I += [] if I else [G]; I.append(np.where(k, .55 * G + .45 * np.nan_to_num(c), G))
    I = np.concatenate([np.pad(i.repeat(2, 0).repeat(2, 1), ((0, 0), (0, 8), (0, 0)), constant_values=1) for i in I], 1); Image.fromarray((I * 255).astype("u1")).save(out)
def test():   # bent sheets, a turn 13 cells wide, known within .2 of a whole turn; the fifth not known at all, and one not known and left out of the count, so that its neighbours differ by one
    z, y, x = np.meshgrid(*[np.arange(112.)] * 3, indexing="ij"); T = ((x + 6 * np.sin(y / 30) + z * .1) / 13).astype("f4"); k = (np.abs(T - np.rint(T)) <= .2) & (np.rint(T) != 4); F, ok, _ = fill(np.where(k, T, 0), k); inn = np.zeros(T.shape, bool); inn[8:-8, 8:-8, 8:-8] = 1; e = np.abs(F - T)[ok & inn]; mid = inn & ~k & (T > .3) & ((T < 2.8) | (T > 5.2)) & (T < 6.8); a = ok[mid].mean(); print(f"filled {a:.3f} of what lies between two known sheets, error half {np.median(e):.3f}, 99 % under {np.quantile(e, .99):.3f}; beside the unknown sheet {ok[(T > 3.3) & (T < 4.7)].mean():.3f}"); assert a > .97 and np.quantile(e, .99) < .05 and ok[(T > 3.3) & (T < 4.7)].mean() == 0
    q = np.where(T > 4, T - 1, T); F, ok, gap = fill(np.where(k, q, 0), k); g = (T > 3.3) & (T < 4.7) & inn; print(f"a sheet left out of the count: tried {gap[g].mean():.2f}, filled {ok[g].mean():.3f}; elsewhere {ok[mid].mean():.3f}"); assert ok[g].mean() < .02 and ok[mid].mean() > .95; print("ok")
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "test": test()
    elif a[0] == "fill": make(a[1], a[2], {k: float(v) for k, v in (x.split("=") for x in (a[a.index("--shift") + 1].split(",") if "--shift" in a else []))})
    elif a[0] == "profile": profile(a[1:])
    elif a[0] == "draw": draw(*a[1:])
