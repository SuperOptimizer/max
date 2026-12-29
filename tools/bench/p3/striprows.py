"""striprows.py OUT PIC.png [--down 4] [--wide 3600] [--from CM --to CM] [--grades 1] [--bar Z] [--um 9.362]: the laid sheet (surfmap.py) as rows, the outer end first, seen from the core outwards, z growing downwards, or upwards for a scroll wound the other way round (the way the writing reads; until 2026-12-26 these pictures were mirrored); ticks each 10 cm with the length from the outer end. Grey: trusted; brownish: likely; dark blue: nothing there yet; dull blue: bridged (bridge.py); red: two places want the pixel. --bar: a yellow line at that slice of the scan. On top: how much length and surface is papyrus and how much is bridge"""
import sys, numpy as np
from PIL import Image, ImageDraw
A = sys.argv; op = lambda k, d: type(d)(A[A.index(k) + 1]) if k in A else d; O = A[1]; D = op("--down", 4); W = op("--wide", 3600); gr = op("--grades", 1); UM = op("--um", 9.362); h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; mm = Q * D * 2 * UM * 1e-3; ct, g, two = (np.memmap(f"{O}.{e}", "u1", "r", shape=(h, w)) for e in ("ct.u8", "g.u8", "two.u8")); n, m = h // D, w // D
flip = op("--flip", 1)
def small(a): return a[:n * D, :m * D].reshape(n, D, m, D)
cm = np.zeros(4); col = np.zeros((w, 2)); px = (Q * 2 * UM * 1e-4) ** 2
for x in range(0, w, 16000): q = np.asarray(g[:, x:x + 16000]); cm += [(q == i).sum() * px for i in range(4)]; col[x:x + 16000] = np.stack([(q >= 2).sum(0), (q == 1).sum(0)], 1)
L = lambda k: k.sum() * Q * 2 * UM * 1e-6; fo = (col[:, 0] >= col[:, 1]) & (col[:, 0] > 0); cap = f"papyrus followed on {L(fo):.2f} m (there more of the height is seen than bridged); mostly or only bridged {L(~fo & (col[:, 1] > 0)):.2f} m; nothing {L(col.sum(1) == 0):.2f} m.   Trusted {cm[3]:.0f} cm2, most likely {cm[2]:.0f} cm2, bridged {cm[1]:.0f} cm2"
B = np.zeros((n, m), "f4"); K = np.zeros((n, m), "f4"); G = np.zeros((n, m), "f4"); R = np.zeros((n, m), "f4"); Y = np.zeros((n, m), "f4")
for x in range(0, m, 4000): s = slice(x, min(m, x + 4000)); t = slice(s.start * D, s.stop * D); f = lambda a: a[:n * D, t].reshape(n, D, -1, D).astype("f4"); c = f(ct); k = (c > 0).sum((1, 3)); B[:, s] = c.sum((1, 3)) / np.maximum(k, 1); K[:, s] = k / D / D; G[:, s] = (f(g) == 3).sum((1, 3)) / np.maximum(k, 1); R[:, s] = (f(two) > 0).sum((1, 3)) / np.maximum(k, 1); Y[:, s] = (f(g) == 1).sum((1, 3)) / np.maximum(k, 1)
if flip: B, K, G, R, Y = (a[:, ::-1] for a in (B, K, G, R, Y))
a, b = int(op("--from", 0.) * 10 / mm), int(op("--to", 1e9) * 10 / mm); B, K, G, R, Y = (q[:, a:min(b, m)] for q in (B, K, G, R, Y)); m = B.shape[1]; ok = K > .4; lo, hi = np.percentile(B[ok], [2, 99.5]); I = np.clip((B - lo) / (hi - lo), 0, 1) * .88 + .1; C = np.stack([I] * 3, 2)
if gr: lk = np.array([1.08, .86, .62]); C = C * G[..., None] + C * lk * (1 - G[..., None]); C = C * (1 - .6 * R[..., None]) + np.array([.9, .1, .1]) * .6 * R[..., None]; by = np.stack([I * .35 + .02, I * .5 + .06, I * .75 + .16], 2); C = C * (1 - Y[..., None]) + by * Y[..., None]
C[~ok] = [.03, .05, .12]; 
if op("--bar", 0.): z = np.array(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[D // 2:n * D:D, D // 2:w // D * D:D, 0]) * 2 - op("--bar", 0.); z = z[:, ::-1] if flip else z; z = z[:, a:min(b, w // D)]; e = z[1:] * z[:-1] <= 0; C[1:][e] = C[:-1][e] = [1, .95, .1]; cap += f"   Yellow: z {op('--bar', 0.):.0f}, the first barred slice; the ground beyond it reserved, never trained on"
r = np.nonzero(ok.any(1))[0]; C = C[r[0]:r[-1] + 1]; n = len(C); rows = -(-m // W); im = Image.new("RGB", (W + 20, rows * (n + 26) + 10 + 24 * (a == 0)), (0, 0, 0)); d = ImageDraw.Draw(im)
for i in range(rows):
    y = 6 + 24 * (a == 0) + i * (n + 26); x0 = i * W; im.paste(Image.fromarray((np.clip(C[:, x0:x0 + W], 0, 1) * 255).astype("u1")), (10, y + 18))
    for t in range(int(np.ceil((a + x0) * mm / 100)), int((a + min(x0 + W, m)) * mm / 100) + 1): x = 10 + t * 100 / mm - a - x0; d.line([(x, y + 12), (x, y + 18)], fill=(200, 200, 200)); d.text((x + 3, y + 3), f"{t * 10} cm", fill=(200, 200, 200))
if a == 0: d.text((10, 6), cap, fill=(230, 230, 230), font_size=18)
im.save(A[2]); print(cap); print(A[2], im.size, f"{mm:.3f} mm a pixel, {rows} rows")
