"""lowgrade.py O UM [IMP.u32 MARKS.json [SKIP ORDER,SIDE]]: before a laid strip goes out: known ground (grades 2, 3) at a step of the count (O.rim.u8, turnsteps.py) and known ground that tools/uw/geocheck calls impossible is called bridged, in O.g and O.g0, and is no longer "sure"; O.imp.u8: geocheck's kinds, a number a kind as in its marks.json (which goes out with the strip); of several the first in GRAVE. SKIP: kinds not taken"""
import sys, os, json, numpy as np
O, um = sys.argv[1], float(sys.argv[2]); h, w = map(int, open(O + ".txt").read().split()[:2]); mm = (8e-3 * um) ** 2 / 100; L = {e: np.memmap(f"{O}.{e}.u8", "u1", "r+", shape=(h, w)) for e in ("g", "g0", "sure", "rim") if os.path.exists(f"{O}.{e}.u8")}; g = L["g0"] if "g0" in L else L["g"]
B = np.zeros((h, w), bool); say = []; area = lambda m: [round(float(((g == v) & m).sum()) * mm, 1) for v in (3, 2)]
if "rim" in L: m = np.asarray(L["rim"]) > 0; B |= m; say.append(f"at a step of the count: trusted, likely {area(m)} cm2")
if len(sys.argv) > 4:
    K = {v[0]: int(k) - 1 for k, v in json.load(open(sys.argv[4]))["impossible"].items()}; skip = (sys.argv[5] if len(sys.argv) > 5 else "").split(","); F = np.fromfile(sys.argv[3], "<u4").reshape(h, w); i = np.zeros((h, w), "u1"); GRAVE = ("OUT", "CASE", "NOPAP", "CUT", "ORDER", "SIDE", "DOUBLE", "CREASE", "TILT", "SLANT", "CLOSE", "RADIUS", "LONG", "ZIGZAG", "SHORT", "NEEDLE", "FLIP")
    for k in GRAVE[::-1]:
        if k in K and k not in skip: i[(F >> K[k]) & 1 > 0] = 1 + K[k]
    i.tofile(O + ".imp.u8"); B |= i > 0; say.append(f"impossible by geocheck{', without ' + ' and '.join(skip) if any(skip) else ''}: {area(i > 0)} cm2")
say.append(f"both together, now called bridged: {area(B)} of {area(np.ones(1, bool))} cm2")
for e in ("g", "g0"):
    if e in L: q = B & (np.asarray(L[e]) > 1); L[e][q] = 1; L[e].flush()
if "sure" in L: L["sure"][B] = 0; L["sure"].flush()
print("\n".join(say))
