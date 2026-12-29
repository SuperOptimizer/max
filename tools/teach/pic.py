"""pic.py PLACES MAPS PLACE OUT.png [Y0 Y1 X0 X1]: one place as the teachers see it: the CT under the surface (mean of 3 layers at the written face), the person's strokes, and each net's map at the setting docs/labels.md's rule gave
(layer order r, shift 0; stos the greatest of 5 layers), all to the same scale. Needs MAPS/PLACE/native.npy's middle layers as ct.npy (u8 [H][W])."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
I, M, n, out = sys.argv[1:5]; q = np.load(f"{I}/{n}.npz"); H, W = q["HW"]; w = list(map(int, sys.argv[5:9])) or [0, H, 0, W]; d = f"{M}/{n}/"; lab = np.zeros((H, W), np.uint8)
s = np.s_[w[0]:w[1], w[2]:w[3]]; full = lambda f, k: (lambda z: (lambda o: (o.__setitem__(np.s_[int(z["y0"]):int(z["y0"]) + z["reverse"].shape[1], int(z["x0"]):int(z["x0"]) + z["reverse"].shape[2]], z["reverse"][k]), o)[1])(np.zeros((H, W), np.uint8)))(np.load(d + f))
ink = np.array(Image.open(f"dl/strips/c/{n.split('-')[0]}/{n}/ink.png")) if os.path.exists(f"dl/strips/c/{n.split('-')[0]}/{n}/ink.png") else lab; P = [("CT at the written face", np.load(d + "ct.npy")), ("a person's strokes", ink)]
r = [full(f + ".npz", 2).astype(np.float32) for f in ("v3", "v4", "m6")]; P += [("Reader V3 + V4 + Rectina m6", (sum(r) / 3).astype(np.uint8)), ("Studio", full("studio.npz", 2))]
v = np.load(d + "stos.npy")[10:15].max(0); P.append(("stos (3D)", np.kron(v, np.ones((2, 2), np.uint8))[:H, :W]))
if os.path.exists(d + "canonical.npz"): c = np.load(d + "canonical.npz")["reverse"][0]; P.append(("canonical 2.4 um", np.array(Image.fromarray(c).resize((W, H), Image.BOX))))
F = ImageFont.truetype("arial.ttf", 26); T = []
for t, a in P:
    a = np.asarray(a)[s]; im = Image.fromarray(a).convert("RGB"); k = 760 / im.width; im = im.resize((760, int(im.height * k)), Image.BICUBIC); c = Image.new("RGB", (770, im.height + 44), "white"); c.paste(im, (5, 40)); ImageDraw.Draw(c).text((8, 5), t, fill="black", font=F); T.append(np.array(c))
while len(T) % 3: T.append(np.full_like(T[0], 255))
Image.fromarray(np.vstack([np.hstack(T[i:i + 3]) for i in range(0, len(T), 3)])).save(out)
