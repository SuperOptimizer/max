"""curve.py UNITS.json RUNS ARM.. : by step, the mean over the units of U (left out) and S (trained on, the mean of the runs that did), from the folds there are; U by unit"""
import sys,glob; A=sys.argv[1:]; sys.argv=["score.py",*A[:2]]; import numpy as np,score as S
for a in A[2:]:
    T=sorted({int(f.split("-")[-1][:-4]) for f in glob.glob(f"{A[1]}/{a}-f0/val-*.bin")}); print(a.ljust(16)+"U       S       blank>.5 U, S | U by unit")
    for t in T:
        S.step=str(t); u=S.one(a); k=list(u); m=lambda i:np.nanmean([u[x][i] for x in k]); print(f"{t:8d} {len(k):3d}   {m(0):.4f}  {m(5):.4f}  {m(3)*100:4.1f} {m(6)*100:4.1f}% | "+" ".join(f"{x} {u[x][0]:.3f}" for x in k),flush=True)
