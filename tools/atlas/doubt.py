"""doubt.py TILES.tsv GEO.npz OUT: the doubtful ground of a laid strip whose count of turns slips at faces of the solver's 512-voxel cubes (Paris 3's of 26 December: data/p3-unroll-20261226-face-tiles.tsv): counted ground within 2.5 mm (267 voxels of 9.362 um) of a listed bit of a face, inside the bit's 512 x 512 voxels.
TILES: axis, place, where the bit begins on the two other axes (z y x order), share of the links' weight given up there, .. GEO: every 8th counted node of the strip: zyx (scan voxels), row, col, cls (3 trusted, 2 likely), box, boxes.
OUT-boxes.tsv: a line a box of the published inking: counted cm2, doubtful cm2, of that at bits with a share of .1 and of .2 or more, and within .6 mm, and in the narrow mask. OUT-columns.tsv: the doubtful stretches, box by box: rows and columns of the strip, cm2. OUT-mask-wide.txt: the bits as boxes for tools/ens/holdout.py (z0 y0 x0 z1 y1 x1 um scan, voxels of level 0), which sets a label volume to "not known" there: 2.5 mm to both sides of all. OUT-mask.txt: as far as the three nets were found to disagree more (docs/labels.md): 1.25 mm at bits with a share of .5 or more, .6 mm from .2 on, none below"""
import csv, sys
import numpy as np
D, V, UM, SCAN = 267, 9.362, "2.4", "20260427095331"
RULE = lambda h: 134 if h >= .5 else 64 if h >= .2 else 0
def bits(f): return [(r["axis"], int(r["place"]), int(r["other1"]), int(r["other2"]), float(r["share"])) for r in csv.DictReader(open(f, encoding="utf8"), delimiter="\t")]
def near(P, R):
    """(largest share of the bits a point is near to, its distance from the nearest)"""
    s, d = np.zeros(len(P), np.float32), np.full(len(P), 9999, np.float32)
    for a, x in enumerate("zyx"):
        u, v = [i for i in range(3) if i != a]; g = P[:, u] // 512 * 64 + P[:, v] // 512
        for f in sorted({r[1] for r in R if r[0] == x}):
            G = np.zeros(64 * 64, np.float32)
            for r in R:
                if r[0] == x and r[1] == f: G[r[2] // 512 * 64 + r[3] // 512] = r[4]
            i = np.flatnonzero(np.abs(P[:, a] - f + .5) <= D); h = G[g[i]]; k = h > 0; i, h = i[k], h[k]
            s[i] = np.maximum(s[i], h); d[i] = np.minimum(d[i], np.abs(P[i, a] - f + .5))
    return s, d
def main(tiles, geo, out):
    R = bits(tiles); z = np.load(geo); P = z["zyx"].astype(np.int32); A = (64 * V * 1e-4) ** 2; B = [str(b) for b in z["boxes"]]; bx, row, col, ok = z["box"], z["row"].astype(np.int64), z["col"].astype(np.int64), z["cls"] == 3
    k = np.zeros(len(P), bool)
    for lo, w in ((.5, 134), (.2, 64)): k |= near(P, [r for r in R if r[4] >= lo])[1] < w
    s, d = near(P, R); q = s > 0; c = lambda m: np.bincount(bx[m], minlength=len(B)) * A; T = [c(m) for m in (q | True, q, s >= .1, s >= .2, q & (d < .6e3 / V), k)]
    with open(out + "-boxes.tsv", "w", newline="\n") as f:
        f.write("box\tcounted_cm2\tdoubtful_cm2\tshare\tat_share_.1\tat_share_.2\twithin_.6mm\tnarrow_cm2\n")
        for i in np.argsort([-x / max(y, 1e-9) for x, y in zip(T[1], T[0])], kind="stable"): f.write("%s\t%.1f\t%.1f\t%.3f\t%.1f\t%.1f\t%.1f\t%.1f\n" % (B[i], T[0][i], T[1][i], T[1][i] / max(T[0][i], 1e-9), T[2][i], T[3][i], T[4][i], T[5][i]))
    n = 0
    with open(out + "-columns.tsv", "w", newline="\n") as f:   # stretches: 80 x 80 nodes the published pieces stand on, joined along the strip
        f.write("box\trow0\trow1\tcol0\tcol1\tcounted_cm2\tdoubtful_cm2\tnarrow_cm2\n")
        K = np.stack([bx.astype(np.int64), row // 80, col // 80]); o = np.lexsort(K[::-1]); K, dq, dk = K[:, o], q[o].astype(np.int64), k[o].astype(np.int64); e = np.flatnonzero(np.r_[True, (np.diff(K) != 0).any(0)]); t, u = np.diff(np.r_[e, K.shape[1]]), np.add.reduceat(dq, e); y = np.add.reduceat(dk, e); K = K[:, e]; m = u > 0; K, t, u, y = K[:, m], t[m], u[m], y[m]
        j = np.flatnonzero(np.r_[True, (np.diff(K[0]) != 0) | (np.diff(K[1]) != 0) | (np.diff(K[2]) > 1)]); E = np.r_[j[1:], K.shape[1]]
        for a, b in zip(j, E): f.write("%s\t%d\t%d\t%d\t%d\t%.2f\t%.2f\t%.2f\n" % (B[K[0, a]], K[1, a] * 80, K[1, a] * 80 + 80, K[2, a] * 80, K[2, b - 1] * 80 + 80, t[a:b].sum() * A, u[a:b].sum() * A, y[a:b].sum() * A)); n += 1
    for nm, w in (("-mask-wide", lambda h: D), ("-mask", RULE)):
        with open(out + nm + ".txt", "w", newline="\n") as f:
            f.write("# z0 y0 x0 z1 y1 x1 (voxels of the scan's level 0) um scan: doubtful places of the unwrap of 26 December, to both sides of the bad bits of faces\n")
            for x, p, u, v, h in R:
                a = "zyx".index(x); lo, hi = [u, v], [u + 512, v + 512]; lo.insert(a, max(0, p - w(h))); hi.insert(a, p + w(h))
                if w(h): f.write(" ".join(str(4 * i) for i in lo + hi) + f" {UM} {SCAN}\n")
    print("counted %.0f cm2, trusted %.0f; doubtful %.0f (%.1f %%), trusted of it %.0f; at bits of .1 and more %.0f, of .2 and more %.0f; within .6 mm %.0f, 1.25 mm %.0f; %d stretches in %d boxes; the narrow mask %.0f cm2 (%.1f %%), trusted of it %.0f" % (len(P) * A, ok.sum() * A, q.sum() * A, 100 * q.mean(), (q & ok).sum() * A, (s >= .1).sum() * A, (s >= .2).sum() * A, (q & (d < .6e3 / V)).sum() * A, (q & (d < 1.25e3 / V)).sum() * A, n, (T[1] > 0).sum(), k.sum() * A, 100 * k.mean(), (k & ok).sum() * A))
if __name__ == "__main__": main(*sys.argv[1:4])
