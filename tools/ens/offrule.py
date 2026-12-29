"""offrule.py BASE.bin X.bin: does X go in for BASE? On first24's records of the two unseen scrolls: the ink found at the cut that calls 5 % of the blank papyrus ink, and at that same cut the share of the blank beside the sheets (blank by its place) that is called ink; the means of the two
scrolls, X less BASE, errors paired by blocks of 4.4 mm (2,000 draws). in: the ink found not lower by over one error, the score not by over .01 and one error, and the ground beside the sheets called ink less by over two errors, or the ink found higher by over two. Last line: in | out"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ph1"))
from unseen import D, auc, at5
def over(b, p):   # the share of p over the cut that leaves 5 % of b, by the bin, between bins on a line
    q, r = [np.concatenate([np.zeros(v.shape[:-1] + (1,)), np.cumsum(v[..., ::-1].astype(float), -1)], -1) / np.maximum(v.sum(-1, keepdims=True), 1) for v in (b, p)]
    k = np.clip((q <= .05).sum(-1, keepdims=True) - 1, 0, 255); g = lambda v, i: np.take_along_axis(v, i, -1)[..., 0]; a, c, d, e = g(q, k), g(q, k + 1), g(r, k), g(r, k + 1); return d + (e - d) * np.clip((.05 - a) / np.maximum(c - a, 1e-12), 0, 1)
def main(files):
    R = []
    for f in files:
        x = np.fromfile(f, D); x = x[x["item"] // 1000 == 0]; r = np.random.default_rng(1); o = []
        for i in np.unique(x["item"]):
            m = x["item"] == i; g = np.unique(x["at"][m] // 512, axis=0, return_inverse=True)[1].ravel(); G = g.max() + 1; W = np.stack([np.bincount(r.integers(0, G, G), minlength=G) for _ in range(2000)]); h = np.zeros((G, 3, 256)); np.add.at(h, g, x["h"][m]); h = np.concatenate([h.sum(0)[None], np.tensordot(W, h, 1)])
            o.append(np.stack([auc(h[:, 0], h[:, 1]), at5(h[:, 0], h[:, 1]), over(h[:, 1], h[:, 2])]))
        R.append(np.mean(o, 0))
    d = R[1] - R[0]; e = d[:, 1:].std(1); d = d[:, 0]
    for n, a, b, c, s in zip(("score", "ink found at 5 % blank", "beside the sheets called ink there"), R[0][:, 0], R[1][:, 0], d, e): print(f"{n}: {a:.4f} -> {b:.4f}, {c:+.4f} +- {s:.4f}")
    print("in" if d[1] > 2 * e[1] or (d[1] >= -e[1] and d[0] >= -max(.01, e[0]) and d[2] < -2 * e[2]) else "out")
main(sys.argv[1:3])
