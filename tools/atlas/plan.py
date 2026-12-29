"""plan.py DIR HELD.json [N (384)]: DIR/plan.json, the order in which ink.py takes ATLAS-30K's patches: chunks of about N patches of one papyrus, neighbours along z together (they share CT). Groups, in this order: papyri of up to 700 patches, whole, the largest first; the large ones in turns, a chunk each, spread evenly; those whose written side is open (PHerc1756p, PHercMANB); the ones held back whole. HELD.json: id -> "" or why the patch is held back (tools/atlas/held.py): such a patch is inked for the publication and gives no labels. Without PHercParis4 (docs/labels.md)."""
import collections, json, sys
import numpy as np, pyarrow.parquet as pq
D, HF = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 384; held = json.load(open(HF)); S = collections.defaultdict(list)
for i in range(59):
    for t in pq.read_table(f"{D}/parts/{i}.parquet", columns=["id", "scroll", "scan", "voxel_um", "file", "row", "centre_xyz", "area_cm2"]).to_pylist():
        if t["scroll"] == "PHercParis4": continue
        why = held[t["id"]]; S[t["scroll"]].append(dict(id=t["id"], scroll=t["scroll"], scan=t["scan"], voxel_um=t["voxel_um"], file=t["file"], row=t["row"], z=t["centre_xyz"][2], a=round(t["area_cm2"], 4), why=why, lab=why in ("", "?scan")))
P = []; g = np.random.default_rng(3)
for v in S.values(): [v[i].update(pic=1) for i in g.permutation(len(v))[:3]]   # shown on the publication's page: three at random a papyrus
for s, v in S.items():
    v.sort(key=lambda t: t["z"]); n = max(1, round(len(v) / N)); w = all(t["why"][:5] == "whole" for t in v)
    g_ = 3 if w else 2 if s in ("PHerc1756p", "PHercMANB") else 0 if len(v) <= 700 else 1
    for k, q in enumerate(np.array_split(np.arange(len(v)), n)): P.append((g_, k / n - len(v) if g_ == 0 else ((k * 7) % n if n % 7 else k) / n + .5 / n, s, dict(name=f"{s}-{k:02d}", t=[v[i] for i in q])))
P.sort(key=lambda p: p[:3]); json.dump([p[3] for p in P], open(D + "/plan.json", "w")); print(len(P), "chunks", sum(len(p[3]["t"]) for p in P), "patches; for labels", sum(t["lab"] for p in P for t in p[3]["t"]), collections.Counter(t["why"] for p in P for t in p[3]["t"])); print(" ".join(f"{p[3]['name']}:{len(p[3]['t'])}" for p in P))
