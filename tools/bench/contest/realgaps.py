"""realgaps.py OUT LAY.npz UMB FILE.json [N 400, 0: every one] [THIN.npz]: gaps of a laid strip as they are, for whoever would close them: runs of ground not known (.g.u8 under 2) between known rims, 4 to 25 mm wide in the strip, along it (fibres that go round the scroll cross them) and up it. Per gap both rims at up to 9 places .75 mm apart beside the middle one (voxels z y x of the scan's level 0), turn, grade and angle about the centre line on either side, and how the far side's number was got:
round: known ground leads round the gap within 25 mm; far: known ground leads there, by a longer way; turns: only by the count from sheet to sheet; the last kind says nothing against a fibre"""
import sys, os, json, numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import label
O, L, UM, F = sys.argv[1:5]; N = int(sys.argv[5]) if len(sys.argv) > 5 else 400; TH = sys.argv[6] if len(sys.argv) > 6 else None
h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; px = Q * 2e-3 * float(os.environ.get("UM", 9.362)); rng = np.random.default_rng(358)
G = np.fromfile(O + ".g.u8", "u1").reshape(h, w); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); two = np.fromfile(O + ".two.u8", "u1").reshape(h, w) > 0; K = (G >= 2) & ~two & np.isfinite(np.asarray(X[..., 0]))
lo, hi, m = int(4 / px), int(25 / px), 7   # a rim: seven known pixels in a row, half a millimetre
def runs(A):   # row, last known pixel before, first after
    for r in range(48, len(A) - 48, 13):
        e = np.nonzero(np.convolve(A[r], np.ones(m, "i4"), "valid") == m)[0]
        if len(e) > 1:
            for i in np.nonzero((np.diff(e) - m >= lo) & (np.diff(e) - m <= hi))[0]: yield r, e[i] + m - 1, e[i + 1]
C = [("along", *c) for c in runs(K)] + [("up", *c) for c in runs(K.T)]; print(len(C), "runs:", {q: sum(c[0] == q for c in C) for q in ("along", "up")})
s = 4; k4 = K[:h // s * s, :w // s * s].reshape(h // s, s, w // s, s).mean((1, 3)) > .6; far, _ = label(k4)   # known ground in squares of .3 mm, joined by their sides
Z = np.load(L); lf = Z["leaf"] == 0; tr = cKDTree((Z["U"][lf] - [u0, v0]) / Q); T = Z["T"][lf]; U = np.loadtxt(UM); at = lambda q: 2 * np.asarray(X[q], "f8") - .5
def angle(p): return float(np.degrees(np.arctan2(p[1] - np.interp(p[0], U[:, 0], U[:, 1]), p[2] - np.interp(p[0], U[:, 0], U[:, 2]))))
def piece(lab, q):   # the piece of known ground at a rim: the commonest within .6 mm
    a = lab[max(q[0] // s - 2, 0):q[0] // s + 3, max(q[1] // s - 2, 0):q[1] // s + 3]; a = a[a > 0]; return int(np.bincount(a).argmax()) if len(a) else 0
def rim(way, r, a, b):   # both rims along the gap on lines beside: the last pixel of seven known ones in a row, up to 9 pixels into the gap (a lone known speck inside it is no rim)
    A = K if way == "along" else K.T; one, oth = [], []; run = lambda v: np.nonzero(np.convolve(v, np.ones(m, "i4"), "valid") == m)[0]; c = max(a - 26 - m, 0)
    for d in range(-40, 41, 10):
        g = A[r + d]; i = run(g[c:a + 10]); j = run(g[b - 9:b + 27 + m])
        if len(i) and len(j): p, q = c + i[-1] + m - 1, b - 9 + j[0]; one.append((r + d, p) if way == "along" else (p, r + d)); oth.append((r + d, q) if way == "along" else (q, r + d))
    return one, oth
out, mids = [], {"along": [], "up": []}
for i in rng.permutation(len(C)):
    way, r, a, b = C[i]; e = ((r, a), (r, b)) if way == "along" else ((a, r), (b, r)); mid = np.array(e).mean(0)
    if N and (any(np.hypot(*(mid - q)) * px < 6 for q in mids[way]) or len(mids[way]) >= (N * 3 // 4 if way == "along" else N // 4)): continue
    if any(tr.query([q[1], q[0]])[0] > 6 for q in e): continue
    t = [float(T[tr.query([q[1], q[0]])[1]]) for q in e]; one, oth = rim(way, r, a, b); f = [piece(far, q) for q in e]; y0, x0 = (max(int(v // s - 25 / px / s), 0) for v in mid); R = int(50 / px / s); near, _ = label(k4[y0:y0 + R, x0:x0 + R]); n = [piece(near, (q[0] - y0 * s, q[1] - x0 * s)) for q in e]
    mids[way].append(mid); x = [at(q) for q in e]
    out.append({"way": way, "gap_mm": round((b - a) * px, 2), "straight_mm": round(float(np.linalg.norm(x[0] - x[1])) * 1e-3 * float(os.environ.get("UM", 9.362)), 2), "row": int(mid[0]), "column": int(mid[1]), "number_by": "round" if n[0] and n[0] == n[1] else "far" if f[0] and f[0] == f[1] else "turns",
        "sides": [{"turn": round(t[k], 3), "grade": int(G[e[k]]), "angle": round(angle(x[k]), 1), "zyx": [[round(float(v), 1) for v in at(q)] for q in (one, oth)[k]]} for k in (0, 1)]})
# which way the numbers count: neighbours along the rows on known ground
r = rng.integers(0, h, 300000); c = rng.integers(0, w - 14, 300000); ok = K[r, c] & K[r, c + 13]; r, c = r[ok], c[ok]; o = np.lexsort((c, r)); r, c = r[o], c[o]; p, q = at((r, c)), at((r, c + 13)); A = lambda p: np.degrees(np.arctan2(p[:, 1] - np.interp(p[:, 0], U[:, 0], U[:, 1]), p[:, 2] - np.interp(p[:, 0], U[:, 0], U[:, 2])))
da, dt = A(q) - A(p), T[tr.query(np.c_[c + 13, r])[1]] - T[tr.query(np.c_[c, r])[1]]; cr = abs(da) > 180; st = (da + 180) % 360 - 180
say = f"with growing column the angle atan2(y - cy, x - cx) grows on {(st > 0).mean():.3f} of the known ground; T changes by {np.median(dt[~cr]):.3f} (median, a millimetre on) and by {np.median(dt[cr]):.3f} where the angle passes +-180 ({cr.sum()} places); T from {np.nanpercentile(T, .1):.2f} to {np.nanpercentile(T, 99.9):.2f}"; print(say)
json.dump({"scan": os.environ.get("SCAN", "PHerc0358 20250821151737") + f", level 0, {float(os.environ.get('UM', 9.362))} um, z y x", "strip_node_mm": px, "numbers": say, "centre_line_z_y_x": U.tolist(), "gaps": out}, open(F, "w")); print(len(out), "gaps", {k: sum(g["number_by"] == k for g in out) for k in ("round", "far", "turns")}, {k: sum(g["way"] == k for g in out) for k in ("along", "up")}, "with their middle rims on one number:", round(float(np.mean([abs(g["sides"][0]["turn"] - g["sides"][1]["turn"]) < .5 for g in out])), 3))
if TH:   # the known ground, every fourth node both ways
    r, c = np.nonzero((G[::4, ::4] >= 2) & np.isfinite(np.asarray(X[::4, ::4, 0]))); d, j = tr.query(np.c_[c, r] * 4., workers=16); k = d < 6; r, c, j = r[k], c[k], j[k]; x = np.concatenate([np.rint(at((r[i:i + 200000] * 4, c[i:i + 200000] * 4)) * 4).astype("u2") for i in range(0, len(r), 200000)])
    np.savez_compressed(TH, row=(r * 4).astype("u2"), column=(c * 4).astype("i4"), zyx_quarter_voxels=x, turn=T[j].astype("f4"), grade=G[r * 4, c * 4], two=two[r * 4, c * 4], shape=[h, w]); print(TH, len(r), "nodes")
