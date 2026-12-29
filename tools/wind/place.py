"""place.py list DIR SCROLL,.. NET .. | at BOX WINDOW .. > AT | draw OUT.png BOX WINDOW DIR/BOX.u8 NAME=TILES ..: the judge's places, one by one, by eye. WAYS as in judge.py.
list: the pairs of each window of 512^3 at 2.4 um that v3 and the nets get wrong, and the slip along the fibre, in turns; DIR as judge.py reads it, NET as h30-512. A scroll's share in `against` often rests on one or two places.
at: the windows' middles, for bignet tiles .. --side 512 --um UM --at AT --tile R (R: 2 * int(256 * 2.4 / UM)). draw: a cut along the first pair's fibre and across the sheets: the scan, then the whole-turn lines of each NAME; TILES: a folder of bignet's tiles with its AT beside as TILES.at, or of wsm's (v3's, tiles of 192). The blue line starts on the fibre: where it leaves it, the net slips. The two numbers: the slip along each of the two traces (its sign is the net's own)."""
import glob, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import judge as J
Z, VCT = J.Z, J.VCT; P = Z["P"].astype(float); NAME = [str(n) for n in Z["name"]]
def wins(b): return J.windows(P, np.flatnonzero(Z["box"] == b), 512, Z["um"][b])
def listed(D, scrolls, nets):
    v = np.load(f"{D}/v3{VCT}.npy") if VCT else np.stack([Z[c][:, 0] for c in "ABR"], 1); X = [v] + [np.load(f"{D}/{n}{VCT}.npy") for n in nets]; N = ["v3", *nets]
    ok = np.isfinite(np.stack([x[:, 0] for x in X])).all(0); t = [np.median(abs(x[ok, 2])) for x in X]; A, B = (np.stack([x[:, i] * np.sign(x[:, 2]) / q for x, q in zip(X, t)], 1) * t[0] for i in (0, 1)); W = (abs(A) > .5) & (abs(B) > .5) & (A * B > 0)
    for b in [b for s in scrolls for b in range(len(NAME)) if NAME[b].startswith(s + "_")]:
        w = np.flatnonzero(ok & (Z["box"] == b)); print(f"{NAME[b]}: {len(w)} pairs, wrong", *(f"{n} {k}" for n, k in zip(N, W[w].sum(0))))
        for k, (c, i) in enumerate(wins(b)):
            i = i[ok[i]]
            if len(i): print(f"  window {k} at {c.tolist()}: {len(i)} pairs, wrong", *(f"{n} {q} ({s:.2f})" for n, q, s in zip(N, W[i].sum(0), np.median(abs(A[i]), 0))))
def tiles(T, c, um):   # the turns round the place, half the box's cells, and where they begin
    own = os.path.exists(T + ".at"); h = int(256 * 2.4 / um + 1e-6) if own else 96
    if own: k = [list(map(int, l.split())) for l in open(T + ".at")].index([int(x) for x in c]); o = c - h
    else: t = np.array([l.split() for l in open(glob.glob(T + "/*.tsv")[0]) if l[0].isdigit()], int); j = np.abs(t[:, 4:7] + 96 - c).max(1).argmin(); k, o = t[j, 0], t[j, 4:7]
    return gaussian_filter(np.fromfile(f"{T}/t{k:07d}.bin", "u1")[:2 * h ** 3].view("<i2").reshape(h, h, h) / 2048., .7), o
def draw(out, name, win, ct, nets, S=6, w=64, h=40):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(26); b = NAME.index(name); c, ids = wins(b)[int(win)]; p = P[ids[0]]; d = p[1] - p[0]; d /= np.linalg.norm(d); a = p[5] - p[4]; a -= a @ d * d; a /= np.linalg.norm(a); m = p[:2].mean(0); V = np.fromfile(ct, "u1").reshape((384,) * 3)
    u, v = np.meshgrid((np.arange(2 * w * S) + .5) / S - w, (np.arange(2 * h * S) + .5) / S - h); X = m[:, None, None] + d[:, None, None] * u + a[:, None, None] * v; g = map_coordinates(V, X, order=1).astype(float); lo, hi = np.percentile(g[g > 0], (2, 99.5)); g = np.clip((g - lo) / (hi - lo) * 255, 0, 255); at = lambda T, o, x: map_coordinates(T, ((x - o) / 2 - .25).T, order=1, mode="nearest"); F = []
    for n in ["the scan", *nets]:
        I = np.stack([g] * 3, -1); n, _, T = n.partition("=")
        if T:
            T, o = tiles(T, c, Z["um"][b]); Y = (X - np.array(o)[:, None, None]) / 2 - .25; ins = ((Y > -.5) & (Y < len(T) - .5)).all(0); s = map_coordinates(T, Y, order=1, mode="nearest") - at(T, o, p[:1])[0]; f = np.floor(s); e = np.zeros(s.shape, bool); e[:-1] |= f[1:] != f[:-1]; e[:, :-1] |= f[:, 1:] != f[:, :-1]; e &= ins; e |= np.roll(e, 1, 0) | np.roll(e, 1, 1)
            I[~ins] *= .4; I[e] = (255, 170, 0); I[e & (abs(s) < .5)] = (0, 220, 255); g4 = at(T, o, p[:4]); n += f"  {g4[1] - g4[0]:+.2f}  {g4[3] - g4[2]:+.2f}"
        I = Image.fromarray(I.astype("u1")); D = ImageDraw.Draw(I); xy = [((((x - m) @ d) + w) * S, (((x - m) @ a) + h) * S) for x in p[:2]]; D.line(xy, "#ff3030", 2); D.rectangle([0, 0, 12 + D.textlength(n, font), 36], "#000000"); D.text((6, 2), n, "#ffffff", font); F.append(I)
    W, H = F[0].size; O = Image.new("RGB", (2 * W + 8, (len(F) + 1) // 2 * (H + 8) - 8), "#ffffff"); [O.paste(I, (i % 2 * (W + 8), i // 2 * (H + 8))) for i, I in enumerate(F)]; O.save(out)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "list": listed(a[1], a[2].split(","), a[3:])
    elif a[0] == "at": q = wins(NAME.index(a[1])); print("\n".join(" ".join(str(int(x)) for x in q[int(k)][0]) for k in a[2:]))
    elif a[0] == "draw": draw(a[1], a[2], a[3], a[4], a[5:])
