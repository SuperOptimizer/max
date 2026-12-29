"""blindup.py cut INKDIR OUT SEED N [MM 40] [SKIP 0: the best so many left out] | key OUT "0u 1d 2- ..": which way is up? N windows of a strip's ink pictures (ink-NNN.jpg, 18.7 um a pixel, outer end left), those with most thin dark strokes on light, well read ground, each turned by half a turn or not by lot; the lot is written to OUT/key.txt and not printed. key: the answers (u: letters upright as shown, d: upside down, -: cannot tell) against the lot. Letters upright in the picture as it was made: the core lies at their right, the winding sense is right"""
import sys, os, glob, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
if sys.argv[1] == "key":
    K = [l.split() for l in open(sys.argv[2] + "/key.txt")]; A = {int(a[:-1]): a[-1] for a in sys.argv[3].split()}; r = []
    for i, t, f, x, y in K: a = A.get(int(i), "-"); v = "-" if a == "-" else ("upright" if (a == "u") == (t == "0") else "UPSIDE DOWN"); r.append(v); print(i, f, x, y, "turned" if t == "1" else "not turned", "said", a, "->", v)
    print("upright", r.count("upright"), "upside down", r.count("UPSIDE DOWN"), "cannot tell", r.count("-")); sys.exit()
D, O, SEED, N = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); mm = float(sys.argv[6]) if len(sys.argv) > 6 else 40; SK = int(sys.argv[7]) if len(sys.argv) > 7 else 0; os.makedirs(O, exist_ok=True); W = int(mm / .0187); q = 32; c = W // q; P = []
for f in sorted(glob.glob(D + "/ink-???.jpg")):
    im = Image.open(f).convert("L"); w, h = im.size; a = np.asarray(im.resize((w // 8, h // 8), Image.BOX)).astype("f4"); s = 4; H, V = a.shape[0] // s, a.shape[1] // s; a = a[:H * s, :V * s]; d = (a < 80).astype('f8'); L = np.pad(d.cumsum(0).cumsum(1), ((11, 10), (11, 10)), mode='edge'); L[:11] = 0; L[:, :11] = 0; m = (L[21:, 21:] - L[:-21, 21:] - L[21:, :-21] + L[:-21, :-21])[:a.shape[0], :a.shape[1]] / 441; ink = np.where(m < .45, d, -d).reshape(H, s, V, s).mean((1, 3)); no = (abs(a - 128) < 10).reshape(H, s, V, s).mean((1, 3)) > .5
    I, J = [np.pad(u.astype("f8").cumsum(0).cumsum(1), ((1, 0), (1, 0))) for u in (ink * ~no, no)]
    for y in range(0, H - c + 1, c // 4):
        for x in range(0, V - c + 1, c // 4):
            b = [(u[y + c, x + c] - u[y, x + c] - u[y + c, x] + u[y, x]) / c / c for u in (I, J)]
            if b[1] < .15: P.append((-b[0], f, x * q, y * q))
P.sort(); T = []
for p in P:
    if all(p[1] != t[1] or abs(p[2] - t[2]) >= W * .8 or abs(p[3] - t[3]) >= W * .8 for t in T): T.append(p)
    if len(T) == N + SK: break
T = T[SK:]; r = np.random.default_rng(SEED); T = [T[i] for i in r.permutation(len(T))]; t = r.integers(0, 2, len(T))
with open(O + "/key.txt", "w") as k:
    for i, (p, u) in enumerate(zip(T, t)):
        im = Image.open(p[1]).convert("L").crop((p[2], p[3], p[2] + W, p[3] + W)).resize((900, 900), Image.LANCZOS); im = im.transpose(Image.ROTATE_180) if u else im; im.save(f"{O}/b{i}.png"); k.write(f"{i} {u} {os.path.basename(p[1])} {p[2]} {p[3]}\n")
for j in range(0, len(T), 6):
    s = Image.new("L", (1824, 1212), 200); [s.paste(Image.open(f"{O}/b{i}.png").resize((600, 600), Image.LANCZOS), ((i - j) % 3 * 612, (i - j) // 3 * 612)) for i in range(j, min(j + 6, len(T)))]; s.save(f"{O}/s{j // 6}.jpg", quality=80)
print(len(T), "windows")
