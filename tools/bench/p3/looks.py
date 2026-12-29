"""looks.py SCAN UMB OUTDIR SEED JOINED...: 24 places on the joined surfaces, uniform in area (a crossing's weight is its radius; crossings of numbers with a surface under 2 cm2 are too few to matter), each a slice of the CT, 200 x 200 level-2 voxels, up is outwards:
left plain, right with our surface (green) and the next numbers inside (blue) and outside (yellow). key.tsv holds z, radius, number: not to be read before the marks right / wrong / ? are written"""
import sys, os, subprocess, numpy as np
from PIL import Image, ImageDraw
scan, umb, out, seed = sys.argv[1:5]; J = sys.argv[5:]; UW = os.environ["UW"]; TAU = 2 * np.pi; U = np.loadtxt(umb); rng = np.random.default_rng(int(seed)); os.makedirs(out, exist_ok=True); B = []; W = []
for p in J:
    f = open(p, "rb"); _, z, nz, nt, sg = [int(x) if x != b"uwx1" else 0 for x in f.readline().split()]; o = f.tell(); R = np.fromfile(p, "i8", nz * nt + 1, offset=o); m = int(R[-1]); r = np.memmap(p, "f4", "r", o + 8 * len(R), (m,)); no = np.memmap(p, "i4", "r", o + 8 * len(R) + 4 * m, (m,)); B.append((z, nz, nt, R, r, no)); W.append(float(np.sum(r, dtype="f8")))
W = np.array(W) / sum(W); key = []; ims = []; S = 4
for n in range(24):
    k = int(rng.choice(len(B), p=W)); z0, nz, nt, R, r, no = B[k]
    while True:
        i = int(rng.integers(len(r)))
        if rng.uniform(0, 5500) < r[i]: break
    ray = int(np.searchsorted(R, i, "right")) - 1; q, t = divmod(ray, nt); z = z0 + 8 * q; ri = float(r[i]); N = int(no[i]); a0 = TAU * t / nt; cy, cx = np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])
    v = ri + 100 - (np.arange(200 * S) + .5) / S; u = ((np.arange(200 * S) + .5) / S - 100); y = cy + v[:, None] * np.sin(a0) + u * np.cos(a0); x = cx + v[:, None] * np.cos(a0) - u * np.sin(a0); y0, x0, h, w = int(y.min()) - 2, int(x.min()) - 2, int(np.ptp(y)) + 6, int(np.ptp(x)) + 6
    subprocess.run([UW, "box", scan, str(z), str(y0), str(x0), "1", str(h), str(w), out + "/b"], check=True, stdout=subprocess.DEVNULL); V = np.fromfile(out + "/b", np.uint8).reshape(h, w).astype(float); Y, X = y - y0, x - x0; j, l = Y.astype(int), X.astype(int); f, g = Y - j, X - l; im = V[j, l] * (1 - f) * (1 - g) + V[j + 1, l] * f * (1 - g) + V[j, l + 1] * (1 - f) * g + V[j + 1, l + 1] * f * g
    lo, hi = np.percentile(im, [2, 99.7]); G = Image.fromarray((((im - lo) / max(hi - lo, 1)).clip(0, 1) * 255).astype(np.uint8)).convert("RGB"); P = G.copy(); d = ImageDraw.Draw(P)
    for dt in range(-int(140 / ri / TAU * nt) - 2, int(140 / ri / TAU * nt) + 3):
        tt = t + dt; e = q * nt + tt % nt; wrap = tt // nt; a = TAU * tt / nt; s, en = R[e], R[e + 1]
        for rr, nn in zip(r[s:en], no[s:en]):
            c = nn + -1 * -wrap - N   # over the seam at angle 0 a surface's number changes by one (S = number - angle / turn)
            if abs(c) > 1: continue
            py, px = rr * np.sin(a) - ri * np.sin(a0), rr * np.cos(a) - ri * np.cos(a0); vv = py * np.sin(a0) + px * np.cos(a0); uu = py * np.cos(a0) - px * np.sin(a0); X_, Y_ = (uu + 100) * S, (100 - vv) * S
            d.ellipse((X_ - 2.5, Y_ - 2.5, X_ + 2.5, Y_ + 2.5), fill={0: (0, 255, 60), -1: (70, 130, 255), 1: (255, 220, 0)}[int(c)])
    M = Image.new("RGB", (1610, 800)); M.paste(G, (0, 0)); M.paste(P, (810, 0)); ImageDraw.Draw(M).text((8, 6), str(n + 1), fill=(255, 255, 0), font_size=44); ims.append(M); key.append((n + 1, z, round(ri), N))
os.remove(out + "/b"); open(out + "/key.tsv", "w").writelines("\t".join(map(str, k)) + "\n" for k in key)
for s in range(0, 24, 4):
    M = Image.new("RGB", (3230, 1610)); [M.paste(ims[s + k], (k % 2 * 1620, k // 2 * 810)) for k in range(4)]; M.resize((2422, 1207), Image.LANCZOS).save(f"{out}/looks{s // 4 + 1}.jpg", quality=90)
