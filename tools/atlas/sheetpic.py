"""sheetpic.py MAPS OUT: pictures of the ink on a fragment's sheets, from the published maps of fragrun.py (MAPS/*.parquet: id, height, width, mask, v3_fwd .. st_rev, p = (value - 1) / 252): OUT/SHEET-forward.jpg, OUT/SHEET-reverse.jpg at half size (18.7 um a pixel) and OUT/overview.jpg (all sheets, both sides, .15 mm a pixel).
As strippic.py draws a strip: the mean of V3, V4 and Studio, p .25 black to .75 white; grey (60): not read. Each side as one sees it from there: the scans are mirrored in y, so forward lies as stored and reverse is turned left to right"""
import os, sys
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None; K = ("v3", "v4", "st"); F = 8   # the overview: F half-size pixels to one
def half(x, m):
    """mean of 2 x 2 pixels where they were read: 1 .. 255, 0 not read"""
    h, w = (v // 2 for v in x.shape); q = lambda a: a[:2 * h, :2 * w].reshape(h, 2, w, 2).sum((1, 3)); n = q(m); return np.where(n > 0, np.clip(np.rint(((q(x * m) / np.maximum(n, 1) - 1) / 252 - .25) * 510), 1, 255), 0).astype("u1")
def small(v):
    h, w = v.shape; H, W = -(-h // F), -(-w // F); a = np.zeros((H * F, W * F), "f4"); a[:h, :w] = v; q = lambda b: b.reshape(H, F, W, F).sum((1, 3)); n = q((a > 0).astype("f4")); return np.where(n > F * F / 4, q(a) / np.maximum(n, 1), 60).astype("u1")
def main():
    M, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True); C = {}
    for g in sorted(os.listdir(M)):
        if not g.endswith(".parquet"): continue
        for B in pq.ParquetFile(f"{M}/{g}").iter_batches(1):
            r = B.to_pylist()[0]; s = r["height"], r["width"]; a = lambda k: np.frombuffer(r[k], "u1").reshape(s)
            for side, e in (("forward", "fwd"), ("reverse", "rev")):
                N = [a(f"{k}_{e}") for k in K]; m = (a("mask") > 0) & (np.min(N, 0) > 0); v = half(np.mean(N, 0, dtype="f4"), m); v = v[:, ::-1] if side == "reverse" else v
                C[r["id"], side] = small(v); Image.fromarray(np.ascontiguousarray(np.where(v, v, 60).astype("u1"))).save(f"{O}/{r['id']}-{side}.jpg", quality=85)
            print(r["id"], *s, "read %.2f" % m.mean(), flush=True)
    T = ImageFont.load_default(size=22); W = 7000; rows = [[]]; x = 0
    for n in sorted({k[0] for k in C}):
        w = C[n, "forward"].shape[1] * 2 + 36
        if x and x + w > W: rows.append([]); x = 0
        rows[-1].append((n, x)); x += w
    hs = [max(C[n, "forward"].shape[0] for n, _ in R) + 46 for R in rows]; I = Image.new("L", (max(x + C[n, "forward"].shape[1] * 2 + 36 for R in rows for n, x in R), sum(hs) + 50), 25); D = ImageDraw.Draw(I); y = 50
    D.text((8, 10), "Reader V3 + V4 + Studio, mean: black p .25, white p .75, grey not read. Each sheet twice: forward (fwd), reverse (rev), each as seen from its side. Answers of nets, not checked ink.  " + "Bar: 1 cm", fill=235, font=T); b = 10000 / (18.724 * F); e = I.width - 20
    if e - b > 1700: D.rectangle((e - b, 18, e, 26), fill=235)
    for R, h in zip(rows, hs):
        for n, x in R:
            f, r = C[n, "forward"], C[n, "reverse"]; D.text((x + 4, y + 8), n + " fwd", fill=235, font=T); D.text((x + f.shape[1] + 12, y + 8), "rev", fill=235, font=T); I.paste(Image.fromarray(f), (x, y + 38)); I.paste(Image.fromarray(r), (x + f.shape[1] + 8, y + 38))
        y += h
    I.save(f"{O}/overview.jpg", quality=88); print("OVERVIEW", *I.size, len(C) // 2, "sheets")
if __name__ == "__main__": main()
