"""strippic.py MAPS STRIP.json OUT [--strips strips.tsv | --cols A:B] [--side core|outer] [--nets v3,v4,st] [--tmp DIR] [--q 85] [--jobs 1]: pictures of a laid strip's ink at half size (18.7 um a pixel), from the maps ink.py wrote for it (MAPS/*.parquet).
The mean of V3, V4 and Studio, ink dark on light: p .1 and less white, .9 and more black (one scale for all pictures, 27 December 2026; before that p .25 black to .75 white); mid grey: not read. Above and below stand centimetres of the strip from its core end. --side core (the rule): the side that faces the core as a reader sees it, mirrored, so that the outer end lies at the left; outer: seen from outside, the core at the left.
--strips: a picture OUT/ink-NNN.jpg for each line of the unwrap's own strips.tsv (50 cm each, 1 cm shared, from the outer end inwards); --cols A:B: one picture of these columns of the map (nodes). --jobs: so many processes (Linux only), the files among them, then the pictures"""
import csv, json, os, sys, tempfile
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None; UMP = 9.362
def half(x, m):
    """mean of 2 x 2 pixels where they were read: 1 .. 255, 0 not read"""
    h, w = (v // 2 for v in x.shape); q = lambda a: a[:2 * h, :2 * w].reshape(h, 2, w, 2).sum((1, 3)); n = q(m); return np.where(n > 0, np.clip(np.rint(q(x * m) / np.maximum(n, 1)), 1, 255), 0).astype("u1")
def soft(v):
    """the coded mean (0 not read, else 1 + 254 p) as grey: ink dark"""
    return np.where(v == 0, 128, np.rint(255 * (1 - np.clip(((v.astype(np.float32) - 1) / 254 - .1) / .8, 0, 1)))).astype("u1")
def lies(J, side="core"):
    """how a picture lies, for its foot: J["z_down"] (way.py, hand.py) says whether z grows down the rows"""
    return "" if "z_down" not in J else ("The side that faces the core, seen from the core (no mirror image)" if side == "core" else "The side that faces away from the core, seen from outside") + "; z " + ("grows" if J["z_down"] else "falls") + " downwards. Which end was up when it was written is not known from this."
def frame(g, c, e, cm, mirrored, T=84, foot=""):
    """centimetres from the core end (column 0) above and below: a tick a centimetre, a number every one"""
    h, w = g.shape; I = Image.new("L", (w, h + 2 * T + 60 * bool(foot)), 255); I.paste(Image.fromarray(g), (0, T)); D = ImageDraw.Draw(I); F = ImageFont.load_default(52); foot and D.text((12, h + 2 * T + 6), foot, 0, font=ImageFont.load_default(36))
    for k in range(int(np.ceil(c * cm)), int(e * cm) + 1):
        x = (k / cm - c) / (e - c) * w; x = w - 1 - x if mirrored else x
        for y in ((T - 18, T), (T + h, T + h + 18)): D.line((x, *(y[0], x, y[1])), 0, 5)
        if 90 < x < w - 90:
            for y in (4, T + h + 22): D.text((x, y), f"{k} cm", 0, font=F, anchor="ma")
    return I
def lay(g):
    """a file's pieces onto the strip; two files never hold the same ground"""
    V, a, b, K, *_ = X; n = 0
    for B in pq.ParquetFile(g).iter_batches(8, columns=["top", "left", "width", "mask"] + K):
        for r in B.to_pylist():
            y, x, w = r["top"], r["left"], r["width"]
            if x // 2 >= b or (x + w) // 2 < a: continue
            m = np.frombuffer(r["mask"], "u1").reshape(-1, w) > 0; v = np.mean([np.frombuffer(r[k], "u1").reshape(-1, w) for k in K], 0, dtype=np.float32); v = half(v[y % 2:, x % 2:], m[y % 2:, x % 2:]).T; i, j = (x + 1) // 2 - a, (y + 1) // 2
            v = v[max(0, -i):b - a - i]; d = V[max(0, i):, j:][:len(v), :v.shape[1]]; v = v[:len(d), :d.shape[1]]; d[v > 0] = v[v > 0]; n += 1
    return n
def draw(l):
    V, a, b, K, J, O, f, side, q = X; nm, c, e = l; v = np.array(V[int(c * f) - a:int(np.ceil(e * f)) - a]).T; k = v == 0
    if k.all(): return
    frame(np.ascontiguousarray(soft(v)[:, ::-1] if side == "core" else soft(v)), c, e, 8e-4 * J["um"], side == "core", foot=lies(J, side)).save(f"{O}/{nm}.jpg", quality=q); return " ".join(map(str, (nm, *v.shape, "read %.2f" % (1 - k.mean()))))
def main():
    global X
    A = sys.argv; M, J, O = A[1], json.load(open(A[2])), A[3]; opt = lambda k, d: A[A.index(k) + 1] if k in A else d; side, q, jobs = opt("--side", "core"), int(opt("--q", "85")), int(opt("--jobs", "1")); os.makedirs(O, exist_ok=True); f = 4 * J["um"] / UMP   # half-size pixels a node
    c0, c1 = (int(v) for v in opt("--cols", "0:%d" % J["w"]).split(":")); a, b = int(c0 * f), int(np.ceil(c1 * f)); H = int(np.ceil(J["h"] * f)) + 2; K = [f"{k}_{side}" for k in opt("--nets", "v3,v4,st").split(",")]; cm = 8e-4 * J["um"]
    L = [(r["name"].replace("strip", "ink"), max(0, round(J["w"] - (float(r["start_cm"]) + float(r["length_cm"])) / cm)), round(J["w"] - float(r["start_cm"]) / cm)) for r in csv.DictReader(open(opt("--strips", "")), delimiter="\t")] if "--strips" in A else [(f"ink-{c0:06d}-{c1:06d}", c0, c1)]
    with tempfile.TemporaryFile(dir=opt("--tmp", None)) as t:
        X = np.memmap(t, "u1", "w+", shape=(b - a, H)), a, b, K, J, O, f, side, q; F = [f"{M}/{g}" for g in sorted(os.listdir(M)) if g.endswith(".parquet")]   # (columns first: the strip is cut by columns)
        if jobs > 1 and os.name == "posix":
            import multiprocessing as mp   # (forked: all write into the one map)
            with mp.get_context("fork").Pool(jobs) as p: n = sum(p.imap_unordered(lay, F)); [r and print(r, flush=True) for r in p.imap(draw, L)]
        else: n = sum(map(lay, F)); [r and print(r, flush=True) for r in map(draw, L)]
        X = None
    print("PICTURES", n, "pieces,", len(L), "pictures")
if __name__ == "__main__": main()
