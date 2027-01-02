"""font.py: the letters of Aileron (CC0, as Pillow carries it) as distances to their edge, into font.h. Only for who changes it."""
import sys, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
EM, K, R, W = 30, 8, 4, 512; F = ImageFont.load_default(EM * K); S = [chr(c) for c in range(32, 127)] + list("°×–…"); up, down = F.getmetrics(); x = y = tall = 0; A = np.zeros((1024, W), "u1"); G = []
for c in S:
    b = F.getbbox(c, anchor="ls"); adv = F.getlength(c) / K
    if b[2] <= b[0]: G.append((ord(c), adv, 0, 0, 0, 0, 0, 0)); continue
    x0, y0 = b[0] // K - R, b[1] // K - R; w, h = -(-b[2] // K) + R - x0, -(-b[3] // K) + R - y0; I = Image.new("L", (w * K, h * K)); ImageDraw.Draw(I).text((-x0 * K, -y0 * K), c, font=F, fill=255, anchor="ls"); m = (np.asarray(I) > 127).astype("u1")
    d = (cv2.distanceTransform(m, 2, 5) - cv2.distanceTransform(1 - m, 2, 5)) / K; d = cv2.resize(d, (w, h), interpolation=cv2.INTER_AREA); d = np.clip(.5 + d / (2 * R), 0, 1)
    if x + w > W: x = 0; y += tall; tall = 0
    A[y:y + h, x:x + w] = np.round(d * 255); G.append((ord(c), adv, x0, y0, w, h, x, y)); x += w; tall = max(tall, h)
H = y + tall; A = A[:H]; a = np.frombuffer(np.pad(A.ravel(), (0, -A.size % 4)).tobytes(), "<u4")
with open(sys.argv[1], "w", newline="\n") as f:
    f.write(f"/* made by font.py from Aileron (CC0); do not edit */\n#define FONT_EM {EM}\n#define FONT_W {W}\n#define FONT_H {H}\n#define FONT_N {len(G)}\n#define FONT_UP {up / K:.2f}f\nstatic const struct {{ int c; float adv; int x, y, w, h, u, v; }} font_g[] = {{" + ", ".join(f"{{{g[0]}, {g[1]:.3f}f, {', '.join(map(str, g[2:]))}}}" for g in G) + "};\nstatic const unsigned font_px[] = {\n")
    for i in range(0, len(a), 32): f.write(",".join(f"{v}" if v < 10 else f"{v:#x}" for v in a[i:i + 32]) + ",\n")
    f.write("};\n"); print(H, len(G))
