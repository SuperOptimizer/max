"""sheetpic.py MAPS SHEET OUT.png [SCALE (.25)]: the Readers' mean and Studio on a sheet, in both layer orders and both handednesses (4 rows: fwd, rev, fwdm, revm; the mirrored ones shown as the nets saw them), dark = ink, red where both are over their cutoffs."""
import sys
import numpy as np
from PIL import Image, ImageDraw
M, s, o = sys.argv[1:4]; k = float(sys.argv[4]) if len(sys.argv) > 4 else .25; q = {n: np.load(f"{M}/{s}/{n}.npz") for n in ("v3", "v4", "m6", "studio")}; R = []
for d in ("fwd", "rev", "fwdm", "revm"):
    a = {n: z[d] for n, z in q.items()}; ok = np.all([v > 0 for v in a.values()], 0); r = (a["v3"].astype(np.float32) + a["v4"] + a["m6"]) / 3; t = a["studio"].astype(np.float32); hit = ok & (r > .64 * 255) & (t > .85 * 255); row = []
    for v in (r, t):
        g = np.where(ok, 255 - v, 200).astype(np.uint8); g = np.stack([g] * 3, -1); g[hit] = (220, 0, 0); g = g[:, ::-1] if d.endswith("m") else g; im = Image.fromarray(g); im = im.resize((int(im.width * k), int(im.height * k)), Image.BOX); ImageDraw.Draw(im).text((5, 5), f"{s} {d} {'readers' if v is r else 'studio'}", fill=(0, 0, 200)); row.append(np.array(im))
    R.append(np.concatenate(row, 1))
Image.fromarray(np.concatenate([np.concatenate(R[:2], 1), np.concatenate(R[2:], 1)], 0)).save(o)
