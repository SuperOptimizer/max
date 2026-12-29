"""otherways.py atlas OUT.npz N SHARD.parquet .. | p4 OUT.npz N FIBRES_DIR UMBILICUS.json: ways along one sheet for longway.py from two other sources (docs/fibre.md, section 10). They hold no steps from one sheet to the next, so a net's own count of a turn is given to `say` (NAME:.93).
atlas  N patches of ATLAS-30K a scroll by chance (SKIP=PHerc1447,..: not of these), at most one of a group of joined patches: three rows and three columns of the grid each, the longest run without a hole, 1 mm and more. The scan as the patch names it
p4     N pieces of 10 mm by chance of the fibres people followed by hand in Paris 4 (H ones, one piece a fibre), on its 2.4 um scan at 9.6 um; outwards: away from the centre line"""
import glob, json, os, sys
import numpy as np
O = {k: [] for k in ("P", "N", "gap", "sc", "place", "gap_mm", "lines")}; L = []; S = []; U = []; what, out, n = sys.argv[1:4]; n = int(n); rng = np.random.default_rng(27); m = 0
def line(x, v, g):   # points and outward ways -> one every 6 voxels
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; s = np.arange(0, l[-1], 6.); O["P"].append(np.stack([np.interp(s, l, x[:, j]) for j in range(3)], 1).astype("f4")); w = np.stack([np.interp(s, l, v[:, j]) for j in range(3)], 1); O["N"].append((w / np.linalg.norm(w, axis=1, keepdims=True)).astype("f4")); L.append(len(s)); O["gap"].append(g); return l[-1]
def gap(scan, um, place, mm, k):
    global m
    if scan not in S: S.append(scan); U.append(um)
    O["sc"].append(S.index(scan)); O["place"].append(place); O["gap_mm"].append(mm); O["lines"].append(k); m += 1
if what == "atlas":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import atlas, pyarrow.parquet as pq; skip = os.environ.get("SKIP", "").split(","); by = {}
    for f in sys.argv[4:]:
        t = pq.read_table(f, columns=["scroll", "group_uuid"]).to_pydict()
        for i, (s, g) in enumerate(zip(t["scroll"], t["group_uuid"])): s in skip or by.setdefault(s, []).append((f, i, g))
    take = {}
    for s in sorted(by):
        k = {}
        for i in rng.permutation(len(by[s])):
            f, r, g = by[s][i]
            if len(k) < n: k.setdefault(g or (f, r), (f, r))
        for f, r in k.values(): take.setdefault(f, set()).add(r)
    for f in take:
        for p in atlas.read(f, take[f]):
            X, N = p["X"], p["N"]; o = []; b = np.isfinite(X[..., 0]); ij = np.argwhere(b); (y0, x0), (y1, x1) = ij.min(0), ij.max(0)
            for a in (0, 1):
                for q in (.25, .5, .75):
                    i = int(round([y0 + q * (y1 - y0), x0 + q * (x1 - x0)][a])); x, v = (X[i], N[i]) if a == 0 else (X[:, i], N[:, i]); w = np.flatnonzero(np.isfinite(x[:, 0]))
                    if len(w) < 3: continue
                    r = max(np.split(w, np.flatnonzero(np.diff(w) > 1) + 1), key=len)
                    if len(r) > 2 and np.linalg.norm(np.diff(x[r], axis=0), axis=1).sum() * p["um"] > 1000: o.append((x[r].astype("f8"), v[r].astype("f8")))
            if o: mm = max(line(x, v, m) for x, v in o) * p["um"] / 1000; z = p["scan"].split("amazonaws.com/")[1].replace("/volumes/", "/"); gap(z, p["um"], p["scroll"], mm, len(o))   # (errors: a "place" is a scroll)
else:
    C = json.load(open(sys.argv[5]))["control_points"]; C = np.array(sorted([c["z"], c["y"], c["x"]] for c in C), float); F = []
    for f in sorted(glob.glob(sys.argv[4] + "/anon*.json")):
        d = json.load(open(f)); h = d["hv_classification"]
        if (h["manual_tag"] or h["automatic_tag"]) == "H": F.append((os.path.basename(f)[:-5], np.array(d["line_points"], float)[:, ::-1]))
    um = 9.6; z = np.concatenate([p[:, 0] for _, p in F]); print(len(F), "H fibres; z", z.min(), z.max(), "centre line z", C[0, 0], C[-1, 0]); sc = 1 if C[-1, 0] > 40000 else 4
    for i in rng.permutation(len(F))[:n]:
        nm, p = F[i]; p = (p + .5) / 4 - .5; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; w = 10000 / um
        if l[-1] < w: continue
        a = rng.uniform(0, l[-1] - w); x = p[(l >= a) & (l <= a + w)]; c = np.stack([np.interp(x[:, 0], C[:, 0] * sc / 4, C[:, j] * sc / 4) for j in (1, 2)], 1); v = np.c_[np.zeros(len(x)), x[:, 1:] - c]; mm = line(x, v, m) * um / 1000; gap("PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr/2", um, nm, mm, 1)
np.savez_compressed(out, P=np.concatenate(O["P"]), N=np.concatenate(O["N"]), off=np.r_[0, np.cumsum(L)], gap=np.array(O["gap"]), R=np.zeros((0, 2, 3), "f4"), rgap=np.zeros(0, int), sc=np.array(O["sc"]), place=np.array(O["place"]), gap_mm=np.array(O["gap_mm"]), lines=np.array(O["lines"]), scan=np.array(S), um=np.array(U)); print(m, "patches or pieces,", len(L), "ways,", round(sum(n_ * 6 * U[O["sc"][g]] for n_, g in zip(L, O["gap"])) / 1e6, 2), "m;", {s: O["sc"].count(i) for i, s in enumerate(S)})
