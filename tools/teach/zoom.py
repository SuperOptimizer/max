"""zoom.py MAPS LAYERS SHEET ORDER Y X SIZE OUT.png: a square of a sheet at full size: the CT 1 to 2 layers in from the written face taken as the order says, the Readers' mean, Studio; mirrored if ORDER ends in m."""
import sys
import numpy as np
from PIL import Image
M, L, s, d, y, x, S, o = sys.argv[1:9]; y, x, S = int(y), int(x), int(S); w = np.s_[y:y + S, x:x + S]; v = np.load(f"{L}/{s}.npy", mmap_mode="r"); k = (8, 9, 10) if d.startswith("fwd") else (6, 7, 8); c = np.mean([v[i][w] for i in k], 0); lo, hi = np.percentile(c[c > 0], (2, 98)); c = np.clip((c - lo) / (hi - lo), 0, 1) * 255
q = [np.load(f"{M}/{s}/{n}.npz")[d][w].astype(np.float32) for n in ("v3", "v4", "m6", "studio")]; r = np.concatenate([a[:, ::-1] if d.endswith("m") else a for a in (c, 255 - (q[0] + q[1] + q[2]) / 3, 255 - q[3])], 1); Image.fromarray(r.astype(np.uint8)).save(o)
