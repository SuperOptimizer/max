"""lost.py tiles NET=CKPT NAME=LIST ..  |  lost.py say NET NAME ..     where a net's turns go missing. LIST: box folders, real (ph.i16) or drawn (ph.f32); the net reads one window of 192 about the middle of each.
From points on a sheet's middle straight along the labels' slope to the next sheet's middle: one turn by the labels. d: what the net has there. Beside it the way's length in um, the net's own answer (`band`) at the first of the two, and how deep the picture's dark line between the two sheets is (0: none, 1: as dark as air; the box's 3rd and 90th percentile are air and papyrus)"""
import os, re, sys, subprocess, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter, map_coordinates
S = 192; O = os.environ.get("LOST", "lost"); M = float(os.environ.get("MAG", 1)); IN = float(os.environ.get("INNER", 1))   # MAG: the net sees the middle enlarged so many times; INNER: only starts within the middle 1 / INNER of the window
def head(d): B = {l.split()[0]: l.split()[1:] for l in open(d + "/box.txt") if l.strip()}; n = int(B["n"][0]); return n, float(B["um"][0]), (n - S) // 2 // 2 * 2, B["real"][0].split("/")[0] if "real" in B else "drawn " + (re.search(r"_s(\d+)", d) or [0, "?"])[1]
def steps(a):
    d, t = a; n, um, s, who = head(d); h = n // 2; w = slice(s // 2, s // 2 + 96); P = np.fromfile(d + "/ph.i16", "<i2") / 512. if os.path.exists(d + "/ph.i16") else np.fromfile(d + "/ph.f32", "<f4"); P = P.reshape(h, h, h)[w, w, w].astype("f4")
    if os.path.exists(d + "/ph.i16"): P[P < -60] = np.nan
    see = np.fromfile(d + "/see.u8", "u1").reshape(h, h, h)[w, w, w] if os.path.exists(d + "/see.u8") else np.full(P.shape, 255); P[see < 32] = np.nan; f0 = abs(P - np.rint(P)); P[f0 > .2] = np.nan   # the drawn boxes as sparse as the real ones
    G = gaussian_filter(np.fromfile(d + "/ct.u8", "u1").reshape(n, n, n)[s:s + S, s:s + S, s:s + S].astype("f4"), .7); q = G[::3, ::3, ::3]; air, pap = np.percentile(q[q > 0], (3, 90)); V = gaussian_filter(np.fromfile(t, "<i2", 96 ** 3).reshape(96, 96, 96) / np.float32(2048), .7)
    Bd = np.fromfile(t, "u1")[2 * 96 ** 3:3 * 96 ** 3].reshape(96, 96, 96) / 255.
    if M != 1: y = (np.arange(96) - 47.5) * M + 47.5; y = np.stack(np.meshgrid(y, y, y, indexing="ij")); V, Bd = (map_coordinates(v, y, order=1, mode="nearest") for v in (V, Bd))
    g = np.stack([np.pad((P[tuple(slice(2, None) if i == x else slice(None) for i in range(3))] - P[tuple(slice(0, -2) if i == x else slice(None) for i in range(3))]) / 2, [(1, 1) if i == x else (0, 0) for i in range(3)], constant_values=np.nan) for x in range(3)], -1); l = np.linalg.norm(g, axis=-1)
    c = np.argwhere((abs(P - np.rint(P)) < .06) & np.isfinite(l) & (l > .01) & (l < .3)); r = np.random.default_rng(3); c = c[((c > 3) & (c < 92) & (abs(c - 47.5) < 48 / IN - 1)).all(1)]; c = c[r.permutation(len(c))[:4000]]
    if len(c) < 200: return np.zeros((0, 7)), who
    N = g[tuple(c.T)] / l[tuple(c.T)][:, None]; k0 = np.rint(P[tuple(c.T)]); L = np.arange(2, 30, .5); X = c[:, None] + L[None, :, None] * N[:, None]; ins = ((X > .5) & (X < 94.5) & (abs(X - 47.5) < 48 / IN)).all(2); I = np.clip(np.rint(X).astype(int), 0, 95); T = P[I[..., 0], I[..., 1], I[..., 2]] - k0[:, None]; e = np.where(ins & (T > .8) & (T < 1.2), abs(T - 1), 9); past = np.where(np.isfinite(T) & (T > 1.3), 1, 0).cumsum(1) > 0; e[past] = 9; j = e.argmin(1); ok = e[np.arange(len(c)), j] < .08; c, N, j = c[ok], N[ok], j[ok]; E = c + L[j][:, None] * N
    v = lambda A, Y, m: map_coordinates(A, Y.T * m + (m - 1) / 2, order=1, mode="nearest"); dv = v(V, E, 1) - v(V, c.astype(float), 1); u = np.linspace(0, 1, 17); Q = np.stack([v(G, c + (E - c) * x, 2) for x in u], 1); hi = np.minimum(Q[:, :5].max(1), Q[:, -5:].max(1)); lo = Q[:, 3:-3].min(1); depth = (hi - lo) / max(pap - air, 1)
    sg = np.sign(np.median(dv)) or 1; return np.stack([sg * dv, L[j] * 2 * um, depth, hi, N[:, 0], np.full(len(dv), um), Bd[tuple(c.T)]], 1), who
def tiles(net, sets):
    nm, ck = net.split("=")
    for a in sets:
        s, l = a.split("="); B = open(l).read().split(); T = f"{O}/{s}-{nm}"; os.makedirs(T, exist_ok=True); st = f"{O}/stack.u8"
        with open(st, "wb") as o:
            for d in B:
                n, _, x, _ = head(d); g = np.asarray(np.memmap(d + "/ct.u8", "u1", "r", shape=(n,) * 3)); w = S if M >= 1 else min(int(S / M + 1) // 2 * 2, n); x = x if M >= 1 else min(max(x - (w - S) // 2, 0), n - w); y0 = head(d)[2] + 95.5 - x; g = g[x:x + w, x:x + w, x:x + w]
                if M != 1:
                    from scipy.ndimage import affine_transform
                    g = affine_transform(gaussian_filter(g.astype("f4"), .5 * max(1 / M - 1, 0)), [1 / M] * 3, [y0 - 95.5 / M] * 3, output_shape=(S,) * 3, order=1, mode="constant").round().astype("u1")
                g.tofile(o)
        subprocess.run([os.environ["WSM" if nm == "V3" else "CUBE"], "tiles", ck, st, str(len(B) * S), str(S), str(S), T, "--side", str(S), "--overlap", "0", "--minfg", "0"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); os.remove(st); open(f"{O}/{s}.list", "w").write("\n".join(B) + "\n"); print(s, len(B))
def line(D, k): d = D[k, 0]; return f"{k.sum():7d} | own middle {np.median(D[k, 6]):.2f} | kept {d.mean():.2f} | median {np.median(d):.2f} | under .5: {100 * (d < .5).mean():4.1f} %, over 1.5: {100 * (d > 1.5).mean():4.1f} % | the rest {d[(d >= .5) & (d <= 1.5)].mean():.2f} | of the loss by steps under .5: {(1 - d)[d < .5].sum() / max((1 - d).sum(), 1e-9):.2f}" if d.mean() < .97 else f"{k.sum():7d} | own middle {np.median(D[k, 6]):.2f} | kept {d.mean():.2f} | median {np.median(d):.2f} | under .5: {100 * (d < .5).mean():4.1f} %, over 1.5: {100 * (d > 1.5).mean():4.1f} %"
def say(net, sets):
    R = {}
    with Pool(int(os.environ.get("NP", 6))) as p:
        for s in sets: B = open(f"{O}/{s}.list").read().split(); X = p.map(steps, [(d, f"{O}/{s}-{net}/t{i:07d}.bin") for i, d in enumerate(B)], 1); R[s] = np.concatenate([x for x, _ in X]), np.concatenate([[w] * len(x) for x, w in X]), np.concatenate([[i] * len(x) for i, (x, _) in enumerate(X)])
    np.savez(f"{O}/{net}.npz", **{f"{s}_{k}": v for s, r in R.items() for k, v in zip("Dwb", r)})
    for s, (D, w, b) in R.items():
        print(f"== {s}, {len(set(b))} boxes"); print("  all              ", line(D, np.ones(len(D), bool))); u = sorted(set(w)); rg = np.random.default_rng(1); u = u if len(u) > 2 else sorted(set(b)); g = w if len(set(w)) > 2 else b
        e = lambda k, c: (lambda I: np.std([np.sum([x[0] for x in y]) / max(np.sum([x[1] for x in y]), 1) for y in ([I[j] for j in rg.integers(0, len(I), len(I))] for _ in range(1000))]))([(D[k & (g == x), c].sum(), (k & (g == x)).sum()) for x in u]); print("  errors (scrolls or rolls drawn anew, else boxes): kept", *(f"{lo}-{hi} um {D[k, 0].mean():.3f} +- {e(k, 0):.3f};" for lo, hi in ((80, 110), (110, 140), (140, 180), (180, 230)) for k in [(D[:, 1] >= lo) & (D[:, 1] < hi)] if k.sum() > 100), f"own middle, mean {D[:, 6].mean():.3f} +- {e(np.ones(len(D), bool), 6):.3f}")
        for x in sorted(set(w)): print(f"  {x:17s}", line(D, w == x))
        for lo, hi in ((0, 80), (80, 110), (110, 140), (140, 180), (180, 999)):
            k = (D[:, 1] >= lo) & (D[:, 1] < hi)
            if k.sum() > 100: print(f"  {lo:3d} to {hi:3d} um    ", line(D, k))
        if M != 1 or IN != 1:
            for lo, hi in ((0, 60), (60, 80), (80, 110), (110, 140), (140, 180), (180, 230), (230, 999)):
                k = (D[:, 1] * M >= lo) & (D[:, 1] * M < hi)
                if k.sum() > 100: print(f"  AS SEEN {lo:3d} to {hi:3d}", line(D, k))
        for lo, hi in ((-9, .1), (.1, .25), (.25, .5), (.5, 9)):
            k = (D[:, 2] >= lo) & (D[:, 2] < hi)
            if k.sum() > 100: print(f"  line {lo:4} to {hi:4}", line(D, k))
if __name__ == "__main__": tiles(sys.argv[2], sys.argv[3:]) if sys.argv[1] == "tiles" else say(sys.argv[2], sys.argv[3:])
