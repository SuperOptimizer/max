"""holdbox.py OUT.tsv CELL ROWS.parquet|CANVASDIR ...: hold-out boxes for the trainer (at most 64) that cover evaluation labels: the cells of CELL voxels they touch, joined along x, y, z
while the box stays full, cut to the labels; for a 2.4 um scan in voxels of its 9.6 um level"""
import os, sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels
out, C, P = sys.argv[1], int(sys.argv[2]), []
for f in sys.argv[3:]:
    if f.endswith(".parquet"): P.append(pq.read_table(f)["points_zyx"].combine_chunks().values.values.to_numpy().reshape(-1, 3) / (4 if "2.40um" in f else 1))
    else: c = hlabels.Canvas(f); i, j = np.nonzero((c.vou | c.ink)[::4, ::4]); q = c.a[np.minimum((i * 4 * c.s).astype(int), c.ok.shape[0] - 1), np.minimum((j * 4 * c.s).astype(int), c.ok.shape[1] - 1)]; P.append(q[np.isfinite(q[:, 0])])
P = np.concatenate(P); B = []
for k in np.unique(np.floor(P / C).astype(int), axis=0): q = P[(np.floor(P / C).astype(int) == k).all(1)]; B.append([*np.floor(q.min(0)).astype(int), *np.ceil(q.max(0) + 1).astype(int)])
print(len(P), "points,", len(B), "boxes, all in", np.floor(P.min(0)).astype(int), np.ceil(P.max(0)).astype(int))
if len(B) > 64: raise SystemExit("more than 64: a larger CELL")
open(out, "w", newline="\n").write(f"# evaluation only (docs/labels.md), z0 y0 x0 z1 y1 x1, from {', '.join(os.path.basename(f) for f in sys.argv[3:])}\n" + "".join(" ".join(map(str, b)) + "\n" for b in B))
