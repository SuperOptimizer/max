"""lowgrade.py O UM [IMP.u32 MARKS.json [SKIP ORDER,SIDE]]: before a laid strip goes out: known ground (grades 2, 3) at a step of the count (O.rim.u8, turnsteps.py) and known ground that tools/uw/geocheck calls impossible is called bridged, in O.g and O.g0, and is no longer "sure"; O.imp.u8: geocheck's kinds, a number a kind as in its marks.json (which goes out with the strip); of several the first in GRAVE. SKIP: kinds not taken
DOUBT=1 (finish.sh, the last word on a strip): ground marked for its shape alone (SHAPE: slantwise, stretched, a needle) keeps its place as likely at best, no longer trusted, and stands in O.odd.u8 with the kind's number, not in O.imp: of 60 such places in Paris 4, looked at by eye and mixed blind with 60 unmarked ones, 11 lay wrong and 10 could not be told; of the unmarked none lay wrong. Of these the points that bend by more than two steps (kink(): 16 voxels where points are 8 apart, more than a sheet folded flat back on itself) are impossible all the same, .1 % of the known ground of PHerc1545. O.pre.u8 (finish.py): where the mover had taken such ground down, its grade before"""
import sys, os, json, numpy as np
O, um = sys.argv[1], float(sys.argv[2]); h, w = map(int, open(O + ".txt").read().split()[:2]); mm = (8e-3 * um) ** 2 / 100; L = {e: np.memmap(f"{O}.{e}.u8", "u1", "r+", shape=(h, w)) for e in ("g", "g0", "sure", "rim") if os.path.exists(f"{O}.{e}.u8")}; g = L["g0"] if "g0" in L else L["g"]
def kink(ok, most=8):   # points whose second difference along a row or a column, over three known neighbours, is more than most cells of 2 voxels
    X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); K = np.zeros((h, w), bool)
    for r in range(0, h, 256):
        a = max(r - 1, 0); x = np.asarray(X[a:r + 257]); o = ok[a:r + 257]; k = np.zeros(o.shape, bool); f = lambda p, q, s: (np.nan_to_num(np.linalg.norm(p - 2 * q + s, axis=-1)) > most)
        k[1:-1] |= f(x[2:], x[1:-1], x[:-2]) & o[2:] & o[1:-1] & o[:-2]; k[:, 1:-1] |= f(x[:, 2:], x[:, 1:-1], x[:, :-2]) & o[:, 2:] & o[:, 1:-1] & o[:, :-2]; K[r:r + 256] = k[r - a:r - a + 256]
    return K
B = np.zeros((h, w), bool); say = []; area = lambda m: [round(float(((g == v) & m).sum()) * mm, 1) for v in (3, 2)]
if "rim" in L: m = np.asarray(L["rim"]) > 0; B |= m; say.append(f"at a step of the count: trusted, likely {area(m)} cm2")
if len(sys.argv) > 4:
    K = {v[0]: int(k) - 1 for k, v in json.load(open(sys.argv[4]))["impossible"].items()}; skip = (sys.argv[5] if len(sys.argv) > 5 else "").split(","); F = np.fromfile(sys.argv[3], "<u4").reshape(h, w); i = np.zeros((h, w), "u1"); GRAVE = ("OUT", "CASE", "NOPAP", "CUT", "ORDER", "SIDE", "DOUBLE", "CREASE", "TILT", "SLANT", "CLOSE", "RADIUS", "LONG", "ZIGZAG", "SHORT", "NEEDLE", "FLIP")
    for k in GRAVE[::-1]:
        if k in K and k not in skip: i[(F >> K[k]) & 1 > 0] = 1 + K[k]
    if os.environ.get("DOUBT"):
        SHAPE = [1 + K[k] for k in ("SLANT", "LONG", "NEEDLE") if k in K]; odd = np.where(np.isin(i, SHAPE) & ~B, i, 0).astype("u1"); i[odd > 0] = 0; m = odd > 0; pre = np.fromfile(O + ".pre.u8", "u1").reshape(h, w) if os.path.exists(O + ".pre.u8") else np.zeros((1, 1), "u1"); back = m & (pre >= 2)
        for e in ("g", "g0"):
            if e in L: L[e][m & (np.asarray(L[e]) == 3)] = 2; L[e][back & (np.asarray(L[e]) == 1)] = 2; L[e].flush()
        if "sure" in L: L["sure"][m] = 0
        n = kink((np.asarray(g) >= 2) & (i == 0) & ~B); i[n] = np.where(odd[n] > 0, odd[n], 1 + K.get("LONG", K["SLANT"])); odd[n] = 0; m = odd > 0; say.append(f"bent by more than two steps, impossible: {area(n)} cm2")
        odd.tofile(O + ".odd.u8"); say.append(f"of a doubtful shape and no more: kept as likely, {area(m)[1]} cm2 ({float((back & (g == 2)).sum()) * mm:.1f} that the mover had taken down)")
    i.tofile(O + ".imp.u8"); B |= i > 0; say.append(f"impossible by geocheck{', without ' + ' and '.join(skip) if any(skip) else ''}: {area(i > 0)} cm2")
say.append(f"both together, now called bridged: {area(B)} of {area(np.ones(1, bool))} cm2")
for e in ("g", "g0"):
    if e in L: q = B & (np.asarray(L[e]) > 1); L[e][q] = 1; L[e].flush()
if "sure" in L: L["sure"][B] = 0; L["sure"].flush()
print("\n".join(say))
