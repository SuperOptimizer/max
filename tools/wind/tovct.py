"""tovct.py TRANSFORMS: the judge's boxes (ways.npz) on the vctomo reconstructions -> ways-vct.npz. TRANSFORMS: a folder SCROLL/NEW-to-OLD/transform.json beside align.py (vctomo-align's; its spline is used point by point).
A box moves to where its middle lies, whole voxels, 384 a side again; every trace's point by the spline. Dropped: boxes of scrolls without a vctomo version, traces whose points leave the box, boxes at or above a bar. Columns of the nets are left as they are but v3's, which must be read anew (judge.py v3)."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T = sys.argv[1]; sys.path.insert(0, os.path.dirname(os.path.abspath(T))); import align
Z = dict(np.load(H + "/ways.npz")); P = Z["P"].astype("f8"); keep = np.zeros(len(P), bool); new = {}
bar = {l.split("\t")[0]: l.split("\t")[2] for l in open(H + "/../../data/reserved.tsv") if l[0] != "#"}
for b, (nm, sc, at) in enumerate(zip(Z["name"], Z["scan"], Z["at"])):
    s, old = str(sc).split("/")[0], str(sc).split("/")[1].split("-")[0]; d = [x for x in (os.listdir(f"{T}/{s}") if os.path.isdir(f"{T}/{s}") else []) if x.endswith("-to-" + old)]
    if not d: print(nm, "no vctomo version"); continue
    F = align.Transform(f"{T}/{s}/{d[0]}/transform.json"); f = lambda q: F(np.asarray(q, "f8")[:, ::-1])[:, ::-1]; id_ = d[0].split("-to-")[0]
    lo = np.round(f([at + 191.5])[0] - 191.5).astype(int); w = np.flatnonzero(Z["box"] == b); q = f(P[w].reshape(-1, 3) + at).reshape(-1, 6, 3) - lo; ok = ((q > 1) & (q < 382)).all((1, 2)); lim = bar.get(id_)
    if lim not in (None, "none") and lo[0] + 384 >= float(lim): print(nm, "at the bar"); continue
    P[w] = q; keep[w[ok]] = True; new[b] = (id_, lo); m = np.linalg.norm(q - P[w], axis=-1); print(nm, id_, "moved by", (lo - at).tolist(), f"{ok.sum()} of {len(w)} pairs", "bar", lim)
B = sorted(new); r = {b: i for i, b in enumerate(B)}; k = np.flatnonzero(keep); names = {l.split("/")[1].split("-")[0]: l for l in open(sys.argv[2]).read().split()} if len(sys.argv) > 2 else {}
out = {n: Z[n][k] for n in ("seam", "lead", "part", "A", "B", "R")} | dict(P=P[k].astype("f4"), box=np.array([r[b] for b in Z["box"][k]]), nets=Z["nets"], name=np.array([str(Z["name"][b]) + "-vct" for b in B]), scan=np.array([names.get(new[b][0], f"{str(Z['scan'][b]).split('/')[0]}/{new[b][0]}") for b in B]), at=np.array([new[b][1] for b in B]), um=Z["um"][B], pair=k)
np.savez_compressed(H + "/ways-vct.npz", **out); print(len(k), "pairs in", len(B), "boxes of", len({str(n).split("_")[0] for n in out["name"]}), "scrolls")
