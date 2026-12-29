"""looknew.py DRYDIR OUT ITEM,ITEM...: (on the ink machine; numpy and PIL) the trial crops of a join (train --dry's crop-K.u8), to be looked at before it is armed: OUT/ITEM.png, the four crops with the most ink, each cut three ways through its most inked
plane, the scan and beside it the labels over it (red ink, blue blank of the face, green blank by place); and for every item the share of its ink and blank that lies in air (under the crop's mean less .9 of its spread, over 3^3 voxels), old items beside new ones"""
import glob, os, sys
import numpy as np
from collections import defaultdict
from PIL import Image
d, o, items = sys.argv[1], sys.argv[2], sys.argv[3].split(","); P = 192; W = 290; S = defaultdict(list); C = defaultdict(list); os.makedirs(o, exist_ok=True)
def box(a):
    for x in range(3): a = (a + np.roll(a, 1, x) + np.roll(a, -1, x)) / 3
    return a
for f in glob.glob(d + "/*/crop-*.u8"):
    q = f.split("/"); it = [l.split("\t")[1] for l in open("/".join(q[:-1]) + "/dry.tsv")][int(q[-1][5:-3])]; ct, tg = np.fromfile(f, np.uint8).reshape(2, P, P, P); v = ct[ct > 0].astype(np.float32); mu, sd = v.mean(), v.std(); g = box(ct.astype(np.float32)); air = g < mu - .9 * sd
    ink = tg > 127; bl = tg == 1; pl = tg == 2; S[it].append([ink.sum(), bl.sum(), pl.sum()] + [air[m].mean() if m.any() else np.nan for m in (ink, bl, pl)] + [(g[m].mean() - mu) / sd if m.any() else np.nan for m in (ink, bl)])
    if it in items and ink.any(): C[it] = sorted(C[it] + [(int(ink.sum()), f)], reverse=True)[:4]
print("item\tcrops\tink\tblank\tblank by place\tink in air\tblank in air\tby place in air\tink's brightness\tblank's")
for it, v in sorted(S.items(), key=lambda q: q[0] not in items): v = np.array(v); print(it, len(v), *[f"{x:.0f}" for x in v[:, :3].sum(0)], *[f"{np.nanmean(v[:, k]):.2f}" if np.isfinite(v[:, k]).any() else "-" for k in range(3, 8)], sep="\t")
for it, L in C.items():
    I = Image.new("RGB", (W * 6 + 10, (W + 4) * len(L)))
    for r, (n, f) in enumerate(L):
        ct, tg = np.fromfile(f, np.uint8).reshape(2, P, P, P)
        for ax in range(3):
            s = int((tg > 127).sum(tuple(j for j in range(3) if j != ax)).argmax()); c, l = np.take(ct, s, ax), np.take(tg, s, ax); a = np.repeat(c[..., None], 3, 2); b = a.astype(np.float32)
            for m, col in ((l > 127, (140, 0, 0)), (l == 1, (0, 40, 100)), (l == 2, (0, 80, 0))): b[m] = .5 * b[m] + np.array(col)
            for q, im in enumerate((a, b.astype(np.uint8))): I.paste(Image.fromarray(im).resize((W - 4, W - 4), 0), ((2 * ax + q) * W, r * (W + 4)))
    I.save(f"{o}/{it}.png")
