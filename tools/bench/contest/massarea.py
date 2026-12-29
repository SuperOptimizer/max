# massarea.py RAW3 SHAPEZ_BAR UM ONE UMB: how many cm2 of papyrus are there at all? grey over air of all level-1 chunks below the bar over the grey um of one sheet
import sys, os, numpy as np
from concurrent.futures import ThreadPoolExecutor
R, BAR, UM, ONE = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); F = [f for f in os.listdir(R) if f.count("_") == 2 and f[0].isdigit()]
def one(f):
    z = int(f.split("_")[0]); p = f"{R}/{f}"
    if os.path.getsize(p) != 1 << 21: return np.zeros(4)
    v = np.fromfile(p, "u1").reshape(128, 128, 128); n = int(np.clip(BAR / 2 - z * 128, 0, 128)); v = v[:n].astype("f4"); s = np.clip(v - 45, 0, None); return np.array([s.sum(), (v > 80).sum(), np.minimum(s, 160).sum(), v.size])
with ThreadPoolExecutor(16) as p: T = np.sum(list(p.map(one, F, chunksize=20)), 0)
a = (2 * UM) ** 3 / ONE / 1e8; print(f"{len(F)} chunks; papyrus by grey {T[0] * a:.0f} cm2 of single sheet (grain cut off at 205: {T[2] * a:.0f}); over 80 grey {T[1] * (2 * UM) ** 3 / 1e12:.2f} cm3")
