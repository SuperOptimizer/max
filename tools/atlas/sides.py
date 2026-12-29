"""sides.py DIR FILE.parquet ..: how much ink the nets see on the side held to be written and on the other, papyrus by papyrus (docs/labels.md): a question to the table of sides, never an answer for a patch. Area over p = .5 of what lies 16 pixels or more inside, per net; the error over blocks of about 2 cm
of the scan (bootstrap), since neighbours show the same sheet or the next one. Three rows a net: all; `on`: the CT falls off towards the written side (the mesh lies on the written face); `off`: it falls off the other way (the mesh lies on the back). A net that follows the mesh and not the writing changes sides from `on` to `off`"""
import collections, os, sys
import numpy as np, pyarrow.parquet as pq
D = sys.argv[1]; C = {}
for i in range(59):
    for t in pq.read_table(f"{D}/parts/{i}.parquet", columns=["id", "centre_xyz", "voxel_um"]).to_pylist(): C[t["id"]] = np.array(t["centre_xyz"]) * t["voxel_um"] / 1000
S = collections.defaultdict(list); K = ("v3", "v4", "st", "mean", "ks"); COL = ["id", "scroll", "mask", "written_side", "written_side_from", "ct_profile"] + [f"{k}_{s}" for k in K for s in ("pos", "neg")]
for f in sys.argv[2:]:
    for b in pq.ParquetFile(f).iter_batches(64, columns=COL):
        for r in b.to_pylist():
            m = np.frombuffer(r["mask"], np.uint8) == 2; n = int(m.sum()); q = np.frombuffer(r["ct_profile"], np.uint8).astype(float)
            if n: S[r["scroll"]].append((r["written_side"], r["written_side_from"], C[r["id"]], n, [[int((np.frombuffer(r[f"{k}_{s}"], np.uint8)[m] > 128).sum()) for s in ("pos", "neg")] for k in K], (q[14:24].mean() - q[25:35].mean()) / max(q.std(), 1)))
g = np.random.default_rng(1); only = os.environ.get("NET", "v3,v4,st,mean,ks").split(",")
print("papyrus net rows patches blocks written% other% ratio lo hi")
for s, L0 in sorted(S.items()):
    L0 = [l for l in L0 if l[0] and l[1] == "table"]
    if not L0: print(s, "no side from the table"); continue
    for w in ("all", "on", "off"):
        L = [l for l in L0 if w == "all" or ((l[5] > 0) == (l[0] == "+n")) == (w == "on")]
        if len(L) < 5: print(s, w, len(L)); continue
        key = [tuple((l[2] // 20).astype(int)) for l in L]; u = {k: i for i, k in enumerate(sorted(set(key)))}; ix = np.array([u[k] for k in key]); N = np.bincount(ix, [l[3] for l in L], len(u))
        for j, k in enumerate(K):
            if k not in only: continue
            a = np.array([l[4][j] if l[0] == "+n" else l[4][j][::-1] for l in L], float); W, O = (np.bincount(ix, a[:, c], len(u)) for c in (0, 1)); e = 1e-4 * N.sum() / len(u)
            q = g.integers(0, len(u), (2000, len(u))); R = (W[q].sum(1) + e) / (O[q].sum(1) + e); lo, hi = np.percentile(R, (2.5, 97.5))
            print(s, k, w, len(L), len(u), "%.2f %.2f  %.2f %.2f %.2f" % (100 * W.sum() / N.sum(), 100 * O.sum() / N.sum(), (W.sum() + e) / (O.sum() + e), lo, hi))
