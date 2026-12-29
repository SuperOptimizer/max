"""gapplaces.py THIN.npz GAPS.json N VCT UM OUT [LO,HI]: N places round real gaps of a laid strip drawn at random (seed 358): gaps along it, with a number of their own, under 10 mm; a box holds the middle of both rims and 2.75 mm round them. OUT-places.json, and the strip cropped to them, packed: OUT-strip.xz, .json (strip.py reads it). OUT names the places too (f: f-000 ...). APART=MM: no two drawn gaps nearer than that; then OUT-more.json lists beside each place's own gap the others with both rims 1.5 mm inside its box, at least 2 mm from each other
TRUE=1: the box goes round the gap's true ends (realgap.py's `rims true`), not the list's rims; gaps without five rows of known ground at both ends are left out. NOT=A-more.json,..: gaps read before; none drawn within 4 mm of one. SEED: another drawing"""
import json, os, sys, lzma, numpy as np
SF, GF, N, VCT, UM, OUT = sys.argv[1:7]; N = int(N); UM = float(UM); LO, HI = (int(v) for v in (sys.argv[7] if len(sys.argv) > 7 else "4700,127000").split(",")); MM = 1000 / UM; J = json.load(open(GF)); G = [i for i, g in enumerate(J["gaps"]) if g["way"] == "along" and LO <= g["column"] < HI and g["number_by"] != "turns" and g["gap_mm"] < 10]; o = []; AP = float(os.environ.get("APART", 0)); used = []; rims = lambda g: np.array([s["zyx"][len(s["zyx"]) // 2] for s in g["sides"]]); NM = os.path.basename(OUT); TR = "TRUE" in os.environ; no = 0
old = np.array([rims(J["gaps"][p["gap"]]).mean(0) for f in os.environ.get("NOT", "").split(",") if f for p in json.load(open(f))]).reshape(-1, 3)
if TR: sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import strip; strip.load(SF, J["centre_line_z_y_x"], LO, HI)
def ends(g):   # as in realgap.py
    I, X, w = strip.I, strip.X, g["gap_mm"] / (8 * strip.VX); a, b = g["column"] - w / 2, g["column"] + w / 2; S = [[], []]
    for d in range(-40, 41, 10):
        k = int(round((g["row"] + d) / 4))
        if not 0 <= k < len(I): continue
        c0, c1 = max(int((a - 27) // 4), 0), int(round(a / 4)); e0, e1 = int(round(b / 4)), int((b + 27) // 4) + 2; i = np.nonzero(I[k, c0:c1 + 1] >= 0)[0]; j = np.nonzero(I[k, e0:e1] >= 0)[0]
        if len(i) and len(j): S[0].append(I[k, c0 + i[-1]]); S[1].append(I[k, e0 + j[0]])
    return np.array([X[q[len(q) // 2]] for q in S], "f8") if len(S[0]) >= 5 else None
for k in np.random.default_rng(int(os.environ.get("SEED", 358))).permutation(len(G)):
    g = J["gaps"][G[k]]; P = rims(g); c = P.mean(0)
    if len(o) == N: break
    if len(old) and np.linalg.norm(old - c, axis=1).min() < 4 * MM: continue
    if TR:
        P = ends(g)
        if P is None: no += 1; continue
        c = P.mean(0)
    if AP and used and np.linalg.norm(np.array(used) - c, axis=1).min() < AP * MM: continue
    used.append(c); lo, hi = P.min(0) - 2.75 * MM, P.max(0) + 2.75 * MM; n = (np.ceil((hi - lo) / 96) * 96).astype(int); a = np.maximum(np.rint((lo + hi) / 2 - n / 2).astype(int), 16); o.append(dict(name=f"{NM}-{len(o):03d}", origin=a.tolist(), size=n.tolist(), um=UM, vct=VCT, gap=G[k], gap_mm=g["gap_mm"]))
json.dump(o, open(OUT + "-places.json", "w"))
if TR: print(no, "gaps passed over: no five rows of known ground at both ends")
if AP:
    R = np.array([rims(J["gaps"][i]) for i in G]); more = []
    for p in o:
        a = np.array(p["origin"]) + 1.5 * MM; e = np.array(p["origin"]) + np.array(p["size"]) - 1.5 * MM; C = [R[G.index(p["gap"])].mean(0)]; more.append(dict(p, own=True))
        for i in np.nonzero(((R >= a) & (R < e)).all((1, 2)))[0]:
            if np.linalg.norm(np.array(C) - R[i].mean(0), axis=1).min() >= 2 * MM: C.append(R[i].mean(0)); more.append(dict(p, gap=G[i], gap_mm=J["gaps"][G[i]]["gap_mm"], own=False))
    json.dump(more, open(OUT + "-more.json", "w")); print(len(more), "gaps in the places, their own among them")
Z = np.load(SF); X = Z["zyx_quarter_voxels"].astype("i4"); k = np.zeros(len(X), bool)
for p in o: a = np.array(p["origin"]) * 4; k |= ((X >= a - 240) & (X < a + np.array(p["size"]) * 4 + 240)).all(1)
r, c, q, t = Z["row"][k].astype("i4"), Z["column"][k].astype("i4"), X[k], np.rint(Z["turn"][k].astype("f8") * 1000).astype("i4"); e = np.lexsort((c, r)); v = [r[e], c[e], *(np.diff(q[e, a], prepend=0) for a in range(3)), t[e]]
b = b"".join(np.diff(w, prepend=0).astype("<i4").view("u1").reshape(-1, 4).T.tobytes() for w in v) + np.packbits(Z["two"][k][e]).tobytes() + Z["grade"][k][e].astype("u1").tobytes(); z = lzma.compress(b); open(OUT + "-strip.xz", "wb").write(z); json.dump(dict(n=int(k.sum())), open(OUT + "-strip.json", "w"))
V = np.array([np.prod(p["size"]) for p in o]); print(len(G), "gaps to draw from;", len(o), "places,", round(V.sum() / 96 ** 3), "tiles at most, top z", max(p["origin"][0] + p["size"][0] for p in o), "; strip", int(k.sum()), "nodes", round(len(z) / 1e6, 1), "MB")
