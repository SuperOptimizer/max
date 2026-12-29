"""losssplit.py VAL.tsv NAME=VAL.bin...: the training loss (BCE + dice, crop by crop) of train --val's crops, from their histograms (256 steps of p), split by item: the BCE over the ink and over the blank, the dice part, and what
the best single constant guess for that item would score (q: the constant). A net that knows nothing scores the guess's loss."""
import sys
import numpy as np
D = np.dtype([("item", "<i4"), ("at", "<i4", 3), ("h", "<i4", (3, 256))]); P = np.clip((np.arange(256) + 0) / 255, 1 / 1020, 1 - 1 / 1020); names = [l.split("\t")[0] for l in open(sys.argv[1])]
print("item\tnet\tloss\tBCE of ink\tBCE of blank\tBCE\tdice part\tguess\tq")
for a in sys.argv[2:]:
    n, f = a.split("=", 1); d = np.fromfile(f, D); T = []
    for it in np.unique(d["item"]):
        h = d["h"][d["item"] == it].astype(float); I, B = h[:, 0], h[:, 1] + h[:, 2]; N = I.sum(1) + B.sum(1); I, B, N = I[N > 0], B[N > 0], N[N > 0]; i = I.sum(1)
        bi, bb = I @ -np.log(P), B @ -np.log(1 - P); bce = (bi + bb) / N; dice = 1 - (2 * (I @ P) + 1) / ((I + B) @ P + i + 1); q = np.r_[.001:.05:.001, .05:.95:.01][:, None]
        g = ((i * -np.log(q) + (N - i) * -np.log(1 - q)) / N + 1 - (2 * q * i + 1) / (q * N + i + 1)).mean(1); r = [(bce + dice).mean(), bi.sum() / max(i.sum(), 1), bb.sum() / B.sum(), bce.mean(), dice.mean(), g.min()]; T.append(r)
        print(f"{names[it]}\t{n}\t" + "\t".join(f"{v:.3f}" for v in r) + f"\t{q[g.argmin(), 0]:.3f}  ({(i == 0).mean():.0%} of the crops without ink)")
