"""slope.py OUT.png: judge 1 (vctomo, the 10 scrolls no source touches) against training steps, our net at 2.4 um and synth's at 9.6 um in one picture. The figures stand here; they come from docs/unroll.md and synth's docs/next.md"""
import math, sys
from PIL import Image, ImageDraw, ImageFont
OURS = ("ours, 2.4 um, real unwraps", "#257de0", [(10000, 21.7, 3.9), (18000, 22.3, None), (24000, 20.4, 4.0), (30000, 14.9, 2.8), (58000, 13.4, 3.3), (62000, 13.9, 3.2)])
SYNTH = ("synth's long, 9.6 um, drawn scrolls", "#f47230", [(36200, 20.5, 3.2), (70100, 19.8, 3.2), (140050, 17.5, 3.1)])
K = 3; W, H = 900 * K, 540 * K; I = Image.new("RGB", (W, H), "#ffffff"); D = ImageDraw.Draw(I); f = lambda s, b=0: ImageFont.truetype("C:/Windows/Fonts/segoeui" + ("b" if b else "") + ".ttf", s * K)
T1, T2, G = "#191919", "#666666", "#e6e6e6"; X0, X1, Y0, Y1 = 60 * K, 860 * K, 110 * K, 460 * K; A, B = math.log2(7000), math.log2(420000); x = lambda v: X0 + (X1 - X0) * (math.log2(v) - A) / (B - A); y = lambda v: Y1 - (Y1 - Y0) * v / 30.
D.text((X0 - 30 * K, 16 * K), "Wrong turns against training steps", T1, f(20, 1)); D.text((X0 - 30 * K, 46 * K), "Share of pairs 1 mm apart that both fibre traces call wrong, in %. 10 scrolls no source of ours touches, 1,139 pairs. Bars: one error.", T2, f(13)); D.text((X0 - 30 * K, 65 * K), "Each step to the right on the scale doubles the training.", T2, f(13))
for v in (0, 10, 20, 30): D.line([(X0, y(v)), (X1, y(v))], G if v else "#9c9c9c", K); D.text((X0 - 10 * K, y(v)), str(v), T2, f(13), anchor="rm")
for v in (10, 20, 40, 80, 160, 320): D.line([(x(v * 1000), Y1), (x(v * 1000), Y1 + 5 * K)], "#9c9c9c", K); D.text((x(v * 1000), Y1 + 10 * K), f"{v},000", T2, f(13), anchor="mt")
D.text(((X0 + X1) / 2, Y1 + 34 * K), "steps", T2, f(13), anchor="mt"); a = X0
while a < X1: D.line([(a, y(1.8)), (min(a + 6 * K, X1), y(1.8))], T2, int(1.5 * K)); a += 10 * K
D.text((X0 + 4 * K, y(1.8) - 4 * K), "WSM v3: 1.8", T2, f(13), anchor="lb")
for name, c, P in (OURS, SYNTH):
    for v, w, e in P: e and D.line([(x(v), y(w - e)), (x(v), y(w + e))], c + "", K)
    D.line([(x(p[0]), y(p[1])) for p in P], c, 2 * K) if len(P) > 1 else None; r = 5 * K
    for v, w, e in P: D.ellipse([x(v) - r, y(w) - r, x(v) + r, y(w) + r], c, "#ffffff", 2 * K)
    if len(P) > 1: v, w, e = P[0]; D.text((x(v) - 9 * K, y(w)), f"{w:.1f}", T1, f(15, 1), anchor="rm")
    v, w, e = P[-1]; q = x(v) + 11 * K; D.text((q, y(w)), f"{w:.1f}", T1, f(15, 1), anchor="lm"); D.ellipse([q, y(w) + 15 * K, q + 8 * K, y(w) + 23 * K], c); D.text((q + 13 * K, y(w) + 19 * K), name, T2, f(13), anchor="lm")
I.resize((W // K * 2, H // K * 2), Image.LANCZOS).save(sys.argv[1])
