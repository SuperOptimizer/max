"""plot.py OUT.png "SCROLLS LABEL WRONG ERR" ..: the judge's vctomo row against the number of scrolls the net has learnt from. LABEL: _ for a space, | for a new line; begun with < it stands left of its point, with ^ above it, with ~ the point is grey and beside the row"""
import sys
from PIL import Image, ImageDraw, ImageFont
K = 3; W, H = 900 * K, 560 * K; I = Image.new("RGB", (W, H), "#ffffff"); D = ImageDraw.Draw(I); f = lambda s, b=0: ImageFont.truetype("C:/Windows/Fonts/segoeui" + ("b" if b else "") + ".ttf", s * K)
T1, T2, G, C = "#191919", "#666666", "#e6e6e6", "#257de0"; X0, X1, Y0, Y1 = 70 * K, 850 * K, 120 * K, 480 * K; ym = 30.; xm = 28.
x = lambda v: X0 + (X1 - X0) * v / xm; y = lambda v: Y1 - (Y1 - Y0) * v / ym
D.text((X0 - 40 * K, 20 * K), "Wrong turns on scrolls the net has never seen", T1, f(20, 1)); D.text((X0 - 40 * K, 50 * K), "Share of pairs 1 mm apart that both fibre traces call wrong, in %. 10 scrolls on their newest scans (vctomo), 1,138 pairs.", T2, f(13)); D.text((X0 - 40 * K, 70 * K), "Bars: one error. The nets further right have also trained longer, so the slope is not the scrolls' alone.", T2, f(13))
for v in range(0, 31, 10): D.line([(X0, y(v)), (X1, y(v))], G if v else "#9c9c9c", K); D.text((X0 - 10 * K, y(v)), str(v), T2, f(13), anchor="rm")
for v in range(0, 28, 5): D.text((x(v), Y1 + 10 * K), str(v), T2, f(13), anchor="mt")
D.text(((X0 + X1) / 2, Y1 + 34 * K), "real scrolls the net has learnt from", T2, f(13), anchor="mt")
def dash(v, s):
    a = X0
    while a < X1: D.line([(a, y(v)), (min(a + 6 * K, X1), y(v))], T2, int(1.5 * K)); a += 10 * K
    D.text((X0 + 4 * K, y(v) - 4 * K), s, T2, f(13), anchor="lb")
dash(1.8, "WSM v3: 1.8"); dash(12, "mark for the next stage: 12")
P = [(float(a[0]), " ".join(a[1:-2]).replace("_", " "), float(a[-2]), float(a[-1])) for a in (s.split() for s in sys.argv[2:])]
D.line([(x(p[0]), y(p[2])) for p in P if p[1][0] != "~"], "#a8c8f0", 2 * K); C0 = C
for n, l, w, e in P:   # a label begins with <: to the left of its point; ~: beside the row, grey, to the right, moved a little off the point that shares its place
    k = l[0]; C = "#8a8a8a" if k == "~" else C0; L = l.lstrip("~<^").split("|"); a = x(n) + (9 * K if k == "~" else 0); r = 6 * K
    D.line([(a, y(w - e)), (a, y(w + e))], C, 2 * K); [D.line([(a - 5 * K, y(v)), (a + 5 * K, y(v))], C, 2 * K) for v in (w - e, w + e)]; D.ellipse([a - r, y(w) - r, a + r, y(w) + r], C, "#ffffff", 2 * K)
    if k == "^": D.text((a, y(w + e) - 8 * K), f"{w:.1f}", T1, f(15, 1), anchor="mb"); [D.text((a, y(w + e) - (28 + 15 * (len(L) - 1 - q)) * K), t, T2, f(12), anchor="mb") for q, t in enumerate(L)]; continue
    s_, an = (-1, "r") if k == "<" else (1, "l"); D.text((a + s_ * 11 * K, y(w)), f"{w:.1f}", T1, f(15, 1), anchor=an + "m"); [D.text((a + s_ * 11 * K, y(w) + (17 + 15 * q) * K), t, T2, f(12), anchor=an + "m") for q, t in enumerate(L)]
I.resize((W // K * 2, H // K * 2), Image.LANCZOS).save(sys.argv[1])
