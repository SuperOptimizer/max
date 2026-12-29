"""sample.py SHEETS OUT N [MINCM2 (8)]: N sheets spread evenly through the stack (by their mean y), as a folder of links with its own sheets.tsv for fragrun.py: a look at a fragment before all of it is read"""
import os, sys
import numpy as np, tifffile
S, O, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); m = float(sys.argv[4]) if len(sys.argv) > 4 else 8.; L = open(S + "/sheets.tsv").read().rstrip("\n").split("\n"); R = []
for l in L[1:]:
    k = l.split("\t")[0]
    if float(l.split("\t")[4]) < m: continue
    y = tifffile.imread(f"{S}/{k}/y.tif")[::8, ::8]; R.append((float(y[y >= 0].mean()), k, l))
R.sort(); P = [R[i] for i in sorted({int(round(v)) for v in np.linspace(0, len(R) - 1, N)})]; os.makedirs(O, exist_ok=True)
for _, k, _ in P:
    if not os.path.islink(f"{O}/{k}"): os.symlink(os.path.abspath(f"{S}/{k}"), f"{O}/{k}")
open(O + "/sheets.tsv", "w").write("\n".join([L[0]] + [l for *_, l in P]) + "\n"); print(O, len(R), "sheets of", m, "cm2 or more; took", " ".join(k for _, k, _ in P), "%.0f cm2" % sum(float(l.split("\t")[4]) for *_, l in P))
