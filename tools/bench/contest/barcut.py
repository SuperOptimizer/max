"""barcut.py O BAR: a strip of the lower part alone (lay.sh's O.xyz.f4, .g.u8 ..), whose bridges may reach a little past the scan that was read: every point at or above slice BAR (data/reserved.tsv) is taken out, in place. Prints how much, and refuses if over .002 of the followed papyrus lies there"""
import sys, os, numpy as np
O, BAR = sys.argv[1], float(sys.argv[2]); h, w = map(int, open(O + ".txt").read().split()[:2]); X = np.memmap(O + ".xyz.f4", "f4", "r+", shape=(h, w, 3)); L = {e: np.memmap(f"{O}.{e}.u8", "u1", "r+", shape=(h, w)) for e in ("g", "g0", "ct", "grit", "kind", "sup", "sure", "two", "air") if os.path.exists(f"{O}.{e}.u8")}; n = [0, 0]
for r in range(0, h, 64):
    m = np.asarray(X[r:r + 64, :, 0]) * 2 - .5 >= BAR; k = np.asarray(L["g0" if "g0" in L else "g"][r:r + 64]) >= 2; n[0] += int((m & k).sum()); n[1] += int((m & (np.asarray(L["g"][r:r + 64]) > 0)).sum())
known = sum(int((np.asarray(L["g0" if "g0" in L else "g"][r:r + 64]) >= 2).sum()) for r in range(0, h, 64)); assert n[0] <= .002 * known, f"{n[0]} points of followed papyrus of {known} lie at or above {BAR}: that is no overhang"
for r in range(0, h, 64):
    m = np.asarray(X[r:r + 64, :, 0]) * 2 - .5 >= BAR
    if m.any():
        X[r:r + 64][m] = np.nan
        for v in L.values(): v[r:r + 64][m] = 0
print(f"{n[1]} points ({n[0]} of them followed papyrus) at or above {BAR:.0f} taken out of {h} x {w}")
