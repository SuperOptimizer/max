"""never.py list SCROLL SCAN UM_READ OUT.tsv [HOLDOUT.tsv OLDSCAN]: the ground of a scan that nobody of ours may train on, from data/forbidden.tsv and data/heldout-ink.tsv (and a hold-out of one label set, given in OLDSCAN's voxels, moved by tools/wind/maps-measured.json), in the voxels the scan was read at.
never.py mark O LIST.tsv UM: O.hold.u8, 1 where a point of the laid strip O lies in one of these boxes or within its round of one (sums a box at a time, by blocks of 64 rows and columns whose bounding box comes near). wholeout.py, mappack.py and publish.py take the layer along"""
import sys, os, json, csv, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = H + "/../../../data/"; HEAD = "not_for\tz0\ty0\tx0\tz1\ty1\tx1\tround_um\twhy"
def rows(f): return [r for r in csv.reader(open(f, encoding="utf-8"), delimiter="\t") if r and r[0][0] != "#" and r[0] != "not_for"]
if sys.argv[1] == "list":
    s, scan, um, out = sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]; R = []
    for f in ("forbidden.tsv", "heldout-ink.tsv"):
        for r in rows(D + f):
            if r[1] == s and r[2] == "*" and "kept outside" in r[11]: print("NOT IN THIS LIST: held-out ink ground of", s, "whose place is kept outside the repository")
            if r[1] == s and r[2] == scan and "-" not in r[4:10]: k = um / float(r[3]); k = round(k) if abs(k - round(k)) < .02 else k; b = (np.array([float(v) for v in r[4:10]]) + .5) / k - .5; R.append([r[0], *np.round(b, 1), r[10], r[11]])
    if len(sys.argv) > 6:
        A = np.array(json.load(open(H + "/../../wind/maps-measured.json"))[s][sys.argv[7]][scan])
        for l in open(sys.argv[6]):
            if l.strip() and l[0] != "#":
                b = np.array([float(v) for v in l.split()[:6]]).reshape(2, 3); C = np.array([[b[i >> d & 1, d] for d in range(3)] for i in range(8)]) @ A[:, :3].T + A[:, 3]; R.append(["ink", *np.round(np.r_[C.min(0), C.max(0)], 1), 2500, "held back from " + os.path.basename(sys.argv[6])[8:-4]])
    open(out, "w", newline="\n").write(HEAD + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in R)); print(s, scan, len(R), "boxes", sorted({(r[0], r[-1]) for r in R}))
else:
    O, T, um = sys.argv[2], rows(sys.argv[3]), float(sys.argv[4]); h, w = [int(v) for v in open(O + ".txt").read().split()[:2]]; X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); M = np.memmap(O + ".hold.u8", "u1", "w+", shape=(h, w)); B = [(np.array([float(v) for v in r[1:7]]).reshape(2, 3), float(r[7]) / um) for r in T]; n = 0
    for c in range(0, w, 512):
        P = np.asarray(X[:, c:c + 512]) * 2 - .5; ok = np.isfinite(P[..., 0]); m = np.zeros(ok.shape, bool)
        if not ok.any(): continue
        for r in range(0, h, 64):
            q = P[r:r + 64][ok[r:r + 64]]
            if not len(q): continue
            lo, hi = q.min(0), q.max(0); e = np.zeros(len(q), bool)
            for b, d in B:
                if (lo <= b[1] + d).all() and (hi >= b[0] - d).all(): e |= (np.maximum(np.maximum(b[0] - q, q - b[1]), 0) ** 2).sum(1) <= d * d
            m[r:r + 64][ok[r:r + 64]] = e
        M[:, c:c + 512] = m; n += int(m.sum())
    M.flush(); print("points held back", n, "of", h * w)
