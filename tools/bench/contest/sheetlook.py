"""sheetlook.py SETDIR RAW3 OUTDIR Z [Z ..]: a set of single sheets (sheetcut.py) drawn where they cross the planes Z of the scan (RAW3: rawup.py's chunks, every second voxel), a colour a sheet, on the scan itself: OUTDIR/cut-Z.jpg, the plane left, the same with the sheets right"""
import sys, os, glob, numpy as np
from PIL import Image, ImageDraw
D, R, O = sys.argv[1:4]; os.makedirs(O, exist_ok=True); S = [l.split("\t") for l in open(D + "/sheets.tsv").read().split("\n")[1:] if l]; C = {tuple(map(int, os.path.basename(p).split("_"))) for p in glob.glob(R + "/*_*_*") if not p.endswith(".part") and os.path.getsize(p) == 1 << 21}; rng = np.random.default_rng(7); Q = []
for i in range(len(S)): h = (i * .381966) % 1 * 6; c = np.clip([abs(h - 3) - 1, 2 - abs(h - 2), 2 - abs(h - 4)], 0, 1) * 200 + 55; Q.append(tuple(int(v) for v in c))
for Z in map(int, sys.argv[4:]):
    k = [c for c in C if c[0] == Z // 256]; y0, x0 = min(c[1] for c in k), min(c[2] for c in k); y1, x1 = max(c[1] for c in k) + 1, max(c[2] for c in k) + 1; P = np.zeros(((y1 - y0) * 128, (x1 - x0) * 128), "u1")
    for c in k: P[(c[1] - y0) * 128:(c[1] - y0 + 1) * 128, (c[2] - x0) * 128:(c[2] - x0 + 1) * 128] = np.memmap(f"{R}/{c[0]}_{c[1]}_{c[2]}", "u1", "r", shape=(128, 128, 128))[Z % 256 // 2]
    v = P[P > 0]; a, b = np.percentile(v, (2, 99.5)) if len(v) else (0, 255); I = np.clip((P - float(a)) / max(b - a, 1) * 235, 0, 255).astype("u1"); T = Image.fromarray(I).convert("RGB"); W = ImageDraw.Draw(T); n = 0
    for s, col in zip(S, Q):
        if not float(s[11]) <= Z <= float(s[14]): continue
        z, y, x = [np.asarray(Image.open(f"{D}/{s[0]}/{c}.tif")) for c in "zyx"]; ok = z >= 0; e = ok[1:] & ok[:-1] & ((z[1:] - Z) * (z[:-1] - Z) <= 0) & (z[1:] != z[:-1]); r, c = np.nonzero(e); n += len(r) > 0
        f = (Z - z[r, c]) / (z[r + 1, c] - z[r, c]); p = np.stack([(x[r, c] * (1 - f) + x[r + 1, c] * f) / 2 - x0 * 128, (y[r, c] * (1 - f) + y[r + 1, c] * f) / 2 - y0 * 128], 1); o = np.argsort(c, kind="stable"); p, c = p[o], c[o]
        for i in np.flatnonzero((np.diff(c) <= 1) & (np.linalg.norm(np.diff(p, axis=0), axis=1) < 8)): W.line([tuple(p[i]), tuple(p[i + 1])], fill=col, width=1)
    J = Image.new("RGB", (T.width * 2 + 8, T.height)); J.paste(Image.fromarray(I), (0, 0)); J.paste(T, (T.width + 8, 0)); g = np.argwhere(np.asarray(I) > 0); t, u = g.min(0), g.max(0) + 1; q = [Image.fromarray(np.asarray(J)[t[0]:u[0], d + t[1]:d + u[1]]) for d in (0, T.width + 8)]; J = Image.new("RGB", (q[0].width * 2 + 8, q[0].height)); J.paste(q[0], (0, 0)); J.paste(q[1], (q[0].width + 8, 0)); J.save(f"{O}/cut-{Z:05d}.jpg", quality=80); print(f"cut-{Z:05d}.jpg: {n} sheets", flush=True)
