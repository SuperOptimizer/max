"""zoomsec.py BASE LEVEL UMB OUT Z:Y0:Y1:X0:X1 ..: windows of a section at LEVEL's own pixels (4 voxels each at level 2), twice enlarged, the line in red"""
import subprocess, sys, json, os, numpy as np
from PIL import Image, ImageDraw
B, L, UM, O = sys.argv[1:5]; f = 2 ** int(L) if len(L) == 1 and int(L) < 4 else 4; s = json.load(open(f"{B}/{L}/zarr.json"))["shape"]; U = np.loadtxt(UM); I = []
for q in sys.argv[5:]:
    z, a, b, c, d = map(int, q.split(":")); t = "/dev/shm/zoomsec.u8"; subprocess.check_call(["/root/bin/vcbox", f"{B}/{L}", str(z // f), str(a // f), str(c // f), "1", str((b - a) // f), str((d - c) // f), t, "8"]); v = np.fromfile(t, "u1").reshape((b - a) // f, (d - c) // f); os.remove(t)
    im = Image.fromarray(v).convert("RGB"); k = 1100 / im.size[0]; im = im.resize((1100, round(im.size[1] * k)), Image.LANCZOS); g = ImageDraw.Draw(im); y, x = [np.interp(z, U[:, 0], U[:, i]) for i in (1, 2)]; p = ((x - c) / f * k, (y - a) / f * k); g.ellipse((p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10), outline=(255, 0, 0), width=3)
    for j in range(0, d - c, 500): g.line((j / f * k, 0, j / f * k, 8), fill=(255, 255, 0)); g.text((j / f * k + 2, 8), str(c + j), fill=(255, 255, 0))
    for j in range(0, b - a, 500): g.line((0, j / f * k, 8, j / f * k), fill=(255, 255, 0)); g.text((10, j / f * k - 5), str(a + j), fill=(255, 255, 0))
    g.text((400, 20), f"z {z} line y {y:.0f} x {x:.0f}", fill=(255, 255, 0)); I.append(im)
o = Image.new("RGB", (1100 * min(2, len(I)) + 8, sum(max(i.size[1] for i in I[j:j + 2]) + 8 for j in range(0, len(I), 2)))); y = 0
for j in range(0, len(I), 2):
    for n, i in enumerate(I[j:j + 2]): o.paste(i, (n * 1108, y))
    y += max(i.size[1] for i in I[j:j + 2]) + 8
o.save(O, quality=88)
