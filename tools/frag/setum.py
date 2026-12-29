"""setum.py SETDIR UM: a set of sheets that export.py wrote with another voxel (it knew 8.139 um only until 29 December 2026): areas in sheets.tsv and meta.json, the voxel, and the overview's captions, set to the scan's own UM. Goes on from the voxel meta.json names, so a second run changes nothing"""
import sys, json, os, numpy as np
from PIL import Image, ImageDraw
d, um = sys.argv[1], float(sys.argv[2]); L = [l.split("\t") for l in open(d + "/sheets.tsv").read().split("\n") if l]; C = np.zeros((256, 3), np.uint8); C[90] = 205; C[170] = 90, 150, 255; C[210] = 255, 170, 60; C[40] = 200, 40, 40; T = []
for l in L[1:]:
    p = f"{d}/{l[0]}/meta.json"; m = json.load(open(p)); q = (um / m["voxel_um"]) ** 2; l[4:9] = ["%.2f" % (float(v) * q) for v in l[4:9]]; m["area_cm2"] = round(m["area_cm2"] * q, 2); m["voxel_um"] = um; json.dump(m, open(p, "w"))
    g = np.asarray(Image.open(f"{d}/{l[0]}/filled.png")); T.append((l, Image.fromarray(C[g]).resize((max(g.shape[1] // 6, 1), max(g.shape[0] // 6, 1)), Image.BOX)))
open(d + "/sheets.tsv", "w").write("\n".join("\t".join(l) for l in L) + "\n"); w, h = max(i.width for _, i in T) + 8, max(i.height for _, i in T) + 18; nc = max(1, int((len(T) * h / w * 1.4) ** .5)); O = Image.new("RGB", (nc * w, -(-len(T) // nc) * h), (24, 24, 24)); D = ImageDraw.Draw(O)
for n, (l, im) in enumerate(T): x, y = n % nc * w, n // nc * h; O.paste(im, (x + 4, y + 14)); D.text((x + 4, y + 1), f"{l[0]} {float(l[4]):.1f}", fill=(230, 230, 230))
O.save(d + "/overview-filled.png"); s = lambda c: sum(float(l[c]) for l in L[1:]); print(len(L) - 1, "sheets, %.1f cm2, of it as segmented %.1f, weak band %.1f, smooth %.1f; open holes %.1f" % tuple(s(c) for c in range(4, 9)))
