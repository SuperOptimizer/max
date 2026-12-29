"""atlas_get.py SCROLL ZLO ZHI OUT.npz: ATLAS-30K's patches of a scroll that lie wholly in ZLO .. ZHI (never at or over the bar): their points in scan voxels, z y x, on a grid of rows and columns. A judge only."""
import json, sys, numpy as np, fsspec, pyarrow.parquet as pq
S, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; C = json.load(open(f"pkg/{S}.json")); assert hi <= C["bar"]; A = "https://huggingface.co/datasets/Qualzz20/ATLAS-30K"
W = C.get("old"); mv = (lambda z: W["shift"][0] + (z - W["at"]) * W["stretch"]) if W else (lambda z: 0.)   # patches of an older volume, moved to the one that is read
R = [r for r in json.load(open("data/atlas-meta.json")) if S in r["scroll"] and r["box_min_xyz"][2] + mv(r["box_min_xyz"][2]) >= lo and r["box_max_xyz"][2] + mv(r["box_max_xyz"][2]) < hi]; print(len(R), "patches in the slab,", round(sum(r["area_cm2"] for r in R), 1), "cm2"); G = {}; D = {}
for r in R: G.setdefault((r["file"], r["group"]), []).append(r)
for (f, g), q in sorted(G.items()):
    with fsspec.open(f"{A}/resolve/main/{f}", "rb", block_size=1 << 22).open() as h:
        t = pq.ParquetFile(h).read_row_group(g, columns=["id", "x", "y", "z"])
        for r in q:
            e = {k: t[k][r["row"]].as_py() for k in ("id", "x", "y", "z")}; assert e["id"] == r["id"]; P = np.stack([np.array(e[k], "f4") for k in "zyx"], -1); P[(P < 0).any(-1)] = np.nan; assert np.nanmax(P[..., 0]) < (W or C)["bar"]; s = C["um"] / r["voxel_um"]; P = P / s if abs(s - 1) > .01 else P; D[r["id"]] = P + np.stack([mv(P[..., 0]), np.full(P.shape[:-1], W["shift"][1]), np.full(P.shape[:-1], W["shift"][2])], -1).astype("f4") if W else P
np.savez_compressed(out, **D); json.dump({r["id"]: {k: r[k] for k in ("scan", "voxel_um", "area_cm2", "n_fibers")} for r in R}, open(out + ".json", "w")); print("saved", len(D))
