"""prepopen.py SPEC.json COARSE.u8 OUT: OUT/S.json, S-umb.txt, S-mask.bin, S-slabs.txt for a scroll (run.sh and fromvotes.sh take them as they are): the whole of one without a reserved part; of a contest scroll only the ground below its bar (data/reserved.tsv), in whole shards of 1024 slices ("rows": 1 in SPEC: in whole rows of 128, "upto" in S.json; the picture for the laying, from level 1 in rows of 256, still ends below that).
SPEC: S; scroll; volume; level (0, or 2 where a 2.4 um scan is read at 9.6; the voxels below are that level's); um; shape (z y x); coarse (voxels a side of COARSE's: a whole coarse level, 8 or 16) and its shape; line (centre line, a json with control_points); from, to, x_to: slices below, slices from there up and columns from there on hold no papyrus (a holder); top: where the uppermost slab begins, where the lowest should begin at 0; read: "packed" where the uploads hold this level only at volcomp q 8 (its rows cannot be read one by one): the organisers' lossless packed copy, level 0, line_div, line_map (3 x 4, old to new voxels), line_from (words); mask (grey, 72); k0 (the slab that finds the winding's sense).
Without a reserved part "bar" is only the end of the scan's last file: adapt.py and rawup.py ask for one"""
import json, sys, numpy as np
from scipy import ndimage as nd
C = json.load(open(sys.argv[1])); O = sys.argv[3]; S = C["S"]; NZ, NY, NX = C["shape"]; c = C["coarse"]; th = C.get("mask", 72); A = np.memmap(sys.argv[2], "u1", "r", shape=tuple(C["coarse_shape"]))
import csv, os
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/reserved.tsv"); v = C["volume"].split("-")[0]; b = [r for r in csv.reader(open(R0, encoding="utf-8"), delimiter="\t") if r and r[0] == v]; assert b, f"{v}: not in reserved.tsv"; b = 0 if b[0][2] == "none" else int(b[0][2]); assert b != 0 or [r for r in csv.reader(open(R0, encoding="utf-8"), delimiter="\t") if r and r[0] == v][0][2] == "none", f"{v}: barred whole"
if c == 8: s = [n // 2 * 2 for n in A.shape]; A = np.asarray(A[:s[0], :s[1], :s[2]]).reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2).mean((1, 3, 5))
bar, top = (b, b // (128 if C.get("rows") else 1024) * (128 if C.get("rows") else 1024)) if b else (-(-NZ // 1024) * 1024, NZ); UP = top; A = np.array(A[:bar // 16]); A[:C.get("from", 0) // 16] = 0; A[C.get("to", 1 << 20) // 16:] = 0; A[:, :, C.get("x_to", 1 << 20) // 16:] = 0; P = np.array([(p["z"], p["y"], p["x"]) for p in json.load(open(C["line"]))["control_points"]], "f8") / C.get("line_div", 1); P = P[np.argsort(P[:, 0])]
if "line_map" in C: M = np.array(C["line_map"]); P = P @ M[:, :3].T + M[:, 3]
z = np.arange(0, min(NZ, bar) + 100, 100); u = np.stack([z, np.interp(z, P[:, 0], P[:, 1]), np.interp(z, P[:, 0], P[:, 2])], 1); open(f"{O}/{S}-umb.txt", "w", newline="\n").write("".join("%.1f %.1f %.1f\n" % tuple(r) for r in u)); print(len(P), "points", P[0].round(1), P[-1].round(1))
m = (np.asarray(A) >= th).astype("u1"); lab, n = nd.label(m); s = nd.sum(m, lab, range(1, n + 1)); big = np.isin(lab, 1 + np.nonzero(s >= .002 * s.max())[0]); q = np.nonzero(big.sum((1, 2)) > 20)[0]; za, zb = int(q[0]) * 16, min(int(q[-1] + 1) * 16, top)
open(f"{O}/{S}-mask.bin", "wb").write(b"mask 16 %d %d %d\n" % m.shape + m.tobytes()); print("mask", m.shape, "papyrus", za, zb, "of it", round(float(m.mean()), 4), "Gvox", round(float(m.sum()) * 4096 / 1e9, 1))
T = C.get("top", (min(zb + 24, top) - 710) // 2 * 2); n = 1
while T - 616 * (n - 1) > max(za - 24, 0) and T - 616 * n >= 0: n += 1
if T - 616 * (n - 1) > za + 24: print("LEFT OUT below", T - 616 * (n - 1), ": papyrus from", za)
base, R = None, []
for k in range(0, -n, -1):
    z0 = T + 616 * k; q = np.asarray(big[z0 // 16:(z0 + 744) // 16 + 1]).max(0); y, x = np.nonzero(q); g = [int(v) for v in (y.min() * 16 - 48, (y.max() + 1) * 16 + 48, x.min() * 16 - 48, (x.max() + 1) * 16 + 48)]; r = []
    if base is None: base = (max(g[0], 0) // 2 * 2, max(g[2], 0) // 2 * 2)
    for lo, hi, o, top in ((g[0], g[1], base[0], NY), (g[2], g[3], base[1], NX)):
        a = o + (lo - o) // 154 * 154
        while a < 0: a += 154
        r += [a, min(-(-(hi - a) // 32) * 32, (top - a) // 32 * 32)]
    R.append((k, z0, *r))
open(f"{O}/{S}-slabs.txt", "w", newline="\n").write("".join(" ".join(map(str, r)) + "\n" for r in R[::-1])); print(open(f"{O}/{S}-slabs.txt").read())
D = f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{C['scroll']}/volumes/"; U = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{C['scroll']}/volumes/{C['volume']}.zarr/"; L = C["level"]
PK = f"{D}{C['volume']}-fast-q1-c64-v0.3.2.vcd3d.zarr/{L}/"; json.dump({"url": PK if C.get("read") == "packed" else f"{U}{L}/", "l1": f"{U}{L + 1}/", "packed": PK, "raw": D + "none-the-chunks-are-made-from-the-packed-scan", "umb_from": C["line_from"], "stream": 1, "halve": 1, "q": 1024, "shape": [NZ, NY, NX], "bar": bar, "reserved": f"z from {b}: not read here" if b else "none", "never_train": C.get("never_train", []), "um": C["um"], "base": [T, *base], "mask": th, **({"upto": UP} if b and C.get("rows") else {})}, open(f"{O}/{S}.json", "w", newline="\n"), indent=1)
I = np.pad(m.astype("i4").cumsum(0).cumsum(1).cumsum(2), ((1, 0),) * 3); tot = 0
for k, z0, y0, ny, x0, nx in R[::-1]:
    t = 0
    for s in [(0, 0, 0), (18, 56, 96), (38, 114, 38), (56, 18, 134)]:
        X = [np.arange(a + o, b, 154) for a, o, b in ((z0, s[0], z0 + 616), (y0, s[1], y0 + ny - 191), (x0, s[2], x0 + nx - 191))]; g = [np.clip(v // 16, 0, d) for v, d in zip(X, m.shape)]; h = [np.clip((v + 191) // 16 + 1, 0, d) for v, d in zip(X, m.shape)]; f = lambda a, b, d: I[np.ix_(a, b, d)]
        w = f(h[0], h[1], h[2]) - f(g[0], h[1], h[2]) - f(h[0], g[1], h[2]) - f(h[0], h[1], g[2]) + f(g[0], g[1], h[2]) + f(g[0], h[1], g[2]) + f(h[0], g[1], g[2]) - f(g[0], g[1], g[2]); t += int((w > 0).sum())
    tot += t; print(k, z0, t, end="; ")
print("\n", len(R), "slabs", tot, "tiles")
