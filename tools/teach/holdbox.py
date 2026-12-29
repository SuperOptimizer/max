"""holdbox.py SHEETS ORDERS.tsv OUT.tsv MM SHEET,ROW,COL [...] [random:SEED]: hold-out boxes for a volume made from sheets: MM x MM of a sheet round node ROW, COL (shares 0 to 1 of the mesh's height and width, columns as in the mesh), as the box of voxels round its nodes, 24 voxels wider each way (neighbour
sheets are cut too). random: a sheet drawn by area among those with an order, then a node of it, drawn again until 70% of the window has a mesh. z0 y0 x0 z1 y1 x1, half-open."""
import json, os, sys
import numpy as np, tifffile
S, F, O, MM = sys.argv[1:4] + [float(sys.argv[4])]; L = [l.split("\t") for l in open(F).read().split("\n")[1:] if l]; L = [l for l in L if l[1] in ("rev", "fwd")]; out = ["# hold-out, evaluation only: %s" % " ".join(sys.argv[4:])]
def box(k, u, v):
    a = np.stack([tifffile.imread(f"{S}/{k}/{c}.tif") for c in "zyx"], -1).astype(float); ok = (a >= 0).all(-1); p = a[ok]; st = np.nanmedian(np.linalg.norm(np.diff(np.where(ok[..., None], a, np.nan), axis=0), axis=-1)); r = int(MM * 1000 / 8.139 / st / 2)
    i, j = int(u * a.shape[0]), int(v * a.shape[1]); w = np.s_[max(i - r, 0):i + r, max(j - r, 0):j + r]; q = a[w][ok[w]]; f = len(q) / (4 * r * r)
    return f, (np.concatenate([np.floor(q.min(0)) - 24, np.ceil(q.max(0)) + 25]).astype(int) if len(q) else None)
for t in sys.argv[5:]:
    if t.startswith("random:"):
        g = np.random.default_rng(int(t[7:])); w = np.array([float(l[4]) for l in L])
        while 1:
            k = L[g.choice(len(L), p=w / w.sum())][0]; u, v = g.random(2); f, b = box(k, u, v)
            if f >= .7: break
    else: k, u, v = t.split(","); f, b = box(k, float(u), float(v))
    out.append("\t".join(map(str, np.maximum(b, 0))) + f"\t{k} at {float(u):.2f} {float(v):.2f}, mesh {f:.2f} of the window"); print(out[-1])
open(O, "w", newline="\n").write("\n".join(out) + "\n")
