"""look5.py S BASE LEVEL SLABS UMB OUT [z ..]: five sections (or those named) of a scan's coarse copy over the height the slabs cover, the centre line drawn in: does it go round a middle, and is the line there? z in voxels of the laid level; a pixel of LEVEL is 4 of them"""
import subprocess, sys, json, os, numpy as np
from PIL import Image, ImageDraw
S, B, L, SL, UM, O = sys.argv[1:7]; f = 4; W = 900; s = json.load(open(f"{B}/{L}/zarr.json"))["shape"]; U = np.loadtxt(UM) if os.path.exists(UM) else None
if len(sys.argv) > 7: Z = list(map(int, sys.argv[7:]))
else:
    a = np.loadtxt(SL, ndmin=2) if os.path.exists(SL) else np.array([[0, 0], [0, s[0] * f - 744]]); lo, hi = a[:, 1].min(), a[:, 1].max() + 744; Z = [int(lo + (hi - lo) * t) for t in (.08, .29, .5, .71, .92)]
I = []
for z in Z:
    t = f"/dev/shm/look-{S}.u8"; subprocess.check_call(["/root/bin/vcbox", f"{B}/{L}", str(min(z // f, s[0] - 1)), "0", "0", "1", str(s[1]), str(s[2]), t, "8"]); a = np.fromfile(t, "u1").reshape(s[1], s[2]); os.remove(t); m = a > 0
    if m.sum() < 500: print(S, z, "empty"); continue
    y, x = [np.flatnonzero(m.sum(k) > 12) for k in (1, 0)]; q = (y[0], y[-1] + 1, x[0], x[-1] + 1); im = Image.fromarray(a[q[0]:q[1], q[2]:q[3]]).convert("RGB"); k = min(W / im.size[0], 1000 / im.size[1]); im = im.resize((round(im.size[0] * k), round(im.size[1] * k)), Image.LANCZOS); d = ImageDraw.Draw(im)
    if U is not None: c = [(np.interp(z, U[:, 0], U[:, i]) / f - q[2 * (2 - i) if 0 else (0 if i == 1 else 2)]) * k for i in (1, 2)]; d.ellipse((c[1] - 9, c[0] - 9, c[1] + 9, c[0] + 9), outline=(255, 0, 0), width=3)
    d.text((6, 6), f"{S} z {z}  y {q[0]*f}+ x {q[2]*f}+  /{f/k:.2f}", fill=(255, 255, 0)); I.append(im); print(S, z, "y0 x0", q[0] * f, q[2] * f, "voxels a pixel", round(f / k, 2), "line", None if U is None else [round(float(np.interp(z, U[:, 0], U[:, i]))) for i in (1, 2)])
R = [I[i:i + 2] for i in range(0, len(I), 2)]; h = [max(i.size[1] for i in r) + 6 for r in R]; o = Image.new("RGB", (2 * W + 8, sum(h))); y = 0
for r, e in zip(R, h):
    for j, i in enumerate(r): o.paste(i, (j * (W + 8), y))
    y += e
o.save(O, quality=88)
