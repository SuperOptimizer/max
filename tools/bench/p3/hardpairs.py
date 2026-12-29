"""hardpairs.py: does a net's phase stay on one sheet of hard ground, inside single cubes? (docs/wsm.md, "A second reading, flattened", 3; evaluation only)
(The table made: hardpairs.tsv.gz; v3's answer: hardpairs-v3.txt)
make PUBDIR HARDGROUND.tsv OUT.tsv [CUBES 400]: for each use and slab of hardground.tsv cubes of 192 voxels (level 2 of the scan, 9.36 um) round places drawn by seed on its published sheets, weighted by area, and in each up to 6 pairs of places of that sheet .6, 1.2 and 1.6 mm apart (+- .05, straight line), both at least 16 voxels inside the cube, joined on the mesh inside it. Lines: cube, use, slab, sheet, mm, the cube's corner z y x, both places z y x (voxels of level 2, a voxel's middle at its whole number)
cut OUT.tsv CUBES.u8: the cubes' scan one under the other (N * 192 x 192 x 192), for wsm tiles CUBES.u8 N*192 192 192 DIR --overlap 0
read OUT.tsv DIR: share of pairs over half a turn apart in the net's phase, by use, slab and distance; errors over sheets drawn again; the same with places of the next sheet (7 .. 9 cells off along the normal are not used): a net that says "no change" everywhere would score 0, so the mean turns through the cube are printed beside it"""
import sys, os, gzip, numpy as np
AV = sys.argv; S = 192
def rows(f): L = [l.rstrip("\n").split("\t") for l in (gzip.open(f, "rt") if f.endswith(".gz") else open(f))]; return [dict(zip(L[0], r)) for r in L[1:]]
if AV[1] == "make":
    from PIL import Image
    from scipy.ndimage import label
    PUB, HG, OUT = AV[2:5]; NC = int(AV[5]) if len(AV) > 5 else 400; R = rows(HG); rng = np.random.default_rng(1229); out = []; c = 0
    for use, sl in sorted({(r["use"], int(r["slab"])) for r in R}, key=str):
        q = [r for r in R if r["use"] == use and int(r["slab"]) == sl]; w = np.array([float(r["cm2"]) for r in q]); M = {}; got = 0; z0 = 11944 + 616 * sl + 64
        for i in rng.choice(len(q), 20 * NC, p=w / w.sum()):
            n = q[i]["sheet"]
            if n not in M: P = np.stack([np.asarray(Image.open(f"{PUB}/{n}.{a}.tif"), "f8") for a in "zyx"], 2); M[n] = (P + .5) / 4 - .5, (P > 0).all(2)
            P, k = M[n]; y, x = np.nonzero(k & (P[..., 0] >= z0) & (P[..., 0] < z0 + 616)); j = rng.integers(len(y)); o = np.rint(P[y[j], x[j]] - S / 2 + rng.integers(-32, 33, 3)).astype(int); a, b = max(y[j] - 60, 0), max(x[j] - 60, 0); W = P[a:y[j] + 61, b:x[j] + 61]; m = k[a:y[j] + 61, b:x[j] + 61] & ((W >= o + 16) & (W < o + S - 16)).all(2); l = label(m)[0]; t = l[y[j] - a, x[j] - b]
            if not t: continue
            Q = W[l == t]; e = []
            for mm in (.6, 1.2, 1.6):
                u, v = rng.integers(0, len(Q), (2, 4000)); d = np.linalg.norm(Q[u] - Q[v], axis=1) * 9.362e-3; g = np.nonzero(abs(d - mm) < .05)[0][:6]; e += [(mm, Q[u[h]], Q[v[h]]) for h in g]
            if len(e) < 12: continue
            out += [f"{c}\t{use}\t{sl}\t{n}\t{mm}\t" + "\t".join(map(str, o)) + "\t" + "\t".join(f"{t:.2f}" for t in (*p, *r)) for mm, p, r in e]; c += 1; got += 1
            if got == NC: break
        print(use, sl, got, "cubes")
    open(OUT, "w").write("cube\tuse\tslab\tsheet\tmm\toz\toy\tox\taz\tay\tax\tbz\tby\tbx\n" + "\n".join(out) + "\n"); print(len(out), "pairs")
elif AV[1] == "cut":
    sys.argv = ["x", "x"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import flat as F
    R = rows(AV[2]); C = {int(r["cube"]): np.array([int(r[a]) for a in ("oz", "oy", "ox")]) for r in R}; V = np.memmap(AV[3], "u1", "w+", shape=(len(C) * S, S, S))
    for i in range(len(C)): V[i * S:(i + 1) * S] = F.ct(C[i], C[i] + S, np.stack(np.meshgrid(*[C[i][a] / 2 + np.arange(0, S // 2 + 1, 16) for a in range(3)], indexing="ij"), -1))
    print(len(C), "cubes", V.shape)
else:
    from scipy.ndimage import map_coordinates
    R = rows(AV[2]); D = AV[3]; import glob; pos = {int(l.split()[4]) // S: int(l.split()[0]) for t in glob.glob(D + "/tiles*.tsv") for l in open(t) if l[0].isdigit()}; A = []; last = None
    for r in R:
        i = int(r["cube"])
        if i not in pos or not os.path.exists(f"{D}/t{pos[i]:07d}.bin"): continue
        if last != i: b = np.fromfile(f"{D}/t{pos[i]:07d}.bin", "u1"); p = b[:2 * 96 ** 3].view("<i2").reshape(96, 96, 96) / 2048.; last = i; span = np.ptp(p)
        o = np.array([int(r[a]) for a in ("oz", "oy", "ox")]); X = np.array([[float(r[k + a]) for a in "zyx"] for k in "ab"]); h = (X - o + .5) / 2 - .5; v = map_coordinates(p, h.T, order=1, mode="nearest"); A.append((r["use"], int(r["slab"]), r["sheet"], float(r["mm"]), abs(v[1] - v[0]) > .5, span))
    print(len(A), "pairs read"); rng = np.random.default_rng(0)
    for use, sl in sorted({(a[0], a[1]) for a in A}, key=str):
        for mm in (.6, 1.2, 1.6):
            q = [a for a in A if a[0] == use and a[1] == sl and a[3] == mm]; g = {}; [g.setdefault(a[2], []).append(a[4]) for a in q]; T = np.array([(len(v), sum(v)) for v in g.values()], "f8"); B = [T[k, 1].sum() / T[k, 0].sum() for k in rng.integers(0, len(T), (2000, len(T)))]; print(f"{use} slab {sl}, {mm} mm: {len(q)} pairs on {len(g)} sheets, a turn off {T[:, 1].sum() / T[:, 0].sum():.3f} +- {np.std(B):.3f}; the phase spans {np.mean([a[5] for a in q]):.1f} turns in a cube")
