"""pic.py OUT.jpg BANK TITLE=FOLDER ..      one place (a bank of cut.py, NOLEARN=1 with BEST or COLS), side by side: the scan at the face, the readers' mean, Reader V3 alone, then each net's map (FOLDER/NAME.map of `flat2d read`). Dark is ink, each map in its own scale, one rule for all: white at its middle value, black where its highest hundredth begins.
Each pixel comes from the piece whose rim is farthest. MIRROR=1: mirrored, so that writing reads as on the papyrus (the strips of ours whose core lies on -n). HALF: shrink by it (2). ROW: panels in a row (3). AT=X0:X1,Y0:Y1: only so many cm from the core and from the strip's upper rim. ORDER: the panels in this order, as 0,1,2,3"""
import json, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
H = os.path.dirname(os.path.abspath(__file__)); F2 = H + "/../../out/flat2d" + (".exe" if os.name == "nt" else ""); UM = 9.362
def main():
    out, bank = sys.argv[1:3]; nets = [a.split("=", 1) for a in sys.argv[3:]]; h = np.fromfile(bank + ".idx", "<i8")[:6]; P, n = int(h[1]), int(h[3]); T = [l.split("\t") for l in open(bank + ".tsv").read().splitlines()[1:]]; top, left = [np.array([int(t[k]) for t in T]) for k in (0, 1)]; k = int(os.environ.get("HALF", "2")); y0, x0, y1, x1 = top.min(), left.min(), top.max() + P, left.max() + P
    if os.environ.get("AT"): (a, b), (c, d) = [[int(float(v) * 1e4 / UM) for v in s.split(":")] for s in os.environ["AT"].split(",")]; x0, x1, y0, y1 = max(a, x0), min(b, x1), max(c, y0), min(d, y1)
    raw = np.frombuffer(subprocess.run([F2, "show", bank], stdout=subprocess.PIPE, check=True).stdout, "u1").reshape(n, 4, P, P); e = np.minimum(np.arange(P), np.arange(P)[::-1]); rim = np.minimum(e[:, None], e[None]) + 1
    def flat(a, there=None):
        c = np.zeros((y1 - y0, x1 - x0), "f4"); f = np.zeros(c.shape, "i4")
        for j, (t, l) in enumerate(zip(top, left)):
            p, q, r, s = max(t, y0), min(t + P, y1), max(l, x0), min(l + P, x1)
            if p >= q or r >= s: continue
            i = np.s_[p - t:q - t, r - l:s - l]; o = np.s_[p - y0:q - y0, r - x0:s - x0]; g = np.where(a[j][i] > 0, rim[i], 0); m = g > f[o]; c[o][m] = a[j][i][m]; f[o][m] = g[m]
        return c[:, ::-1] if os.environ.get("MIRROR") == "1" else c
    M = [("mean of the three readers", flat(np.where((raw[:, 1:4] > 0).all(1), raw[:, 1:4].astype("f4").mean(1), 0))), ("Reader V3 alone", flat(raw[:, 1]))] + [(t, flat(np.fromfile(f"{d}/{os.path.basename(bank)}.map", "u1").reshape(n, -1, P, P).astype("f4").mean(1))) for t, d in nets]
    ok = np.all([m > 0 for _, m in M], 0); g = flat(raw[:, 0]); a, b = np.percentile(g[ok], (1, 99)); S = [("scan, at the face", np.clip((g - a) / (b - a), 0, 1) * 255)]
    for t, m in M: lo, hi = np.median(m[ok]), np.percentile(m[ok], 99); S.append((t, 255 - 235 * np.clip((m - lo) / max(hi - lo, 1e-3), 0, 1.08)))
    if os.environ.get("ORDER"): S = [S[int(i)] for i in os.environ["ORDER"].split(",")]
    Yk, Xk = (y1 - y0) // k, (x1 - x0) // k; per = int(os.environ.get("ROW", "3")); rows = -(-len(S) // per); W, G = per * (Xk + 12) + 12, 34; I = Image.new("L", (W, rows * (Yk + G) + 40), 255); d = ImageDraw.Draw(I)
    try: f = ImageFont.truetype("arial.ttf", 20)
    except OSError: f = ImageFont.load_default(20)
    for i, (t, a) in enumerate(S):
        a = a if t[:4] == "scan" else np.where(ok, a, 200); x, y = 12 + i % per * (Xk + 12), i // per * (Yk + G); d.text((x, y + 6), t, 0, f); I.paste(Image.fromarray(a.clip(0, 255).astype("u1")).resize((Xk, Yk), Image.LANCZOS), (x, y + G))
    y = rows * (Yk + G) + 14; d.line((12, y, 12 + 5000 / UM / k, y), 0, 4); d.text((24 + 5000 / UM / k, y - 12), "5 mm    " + os.environ.get("NOTE", os.path.basename(bank)), 0, f); I.save(out, **(dict(quality=88) if out.endswith("jpg") else {})); print(out, I.size)
main()
