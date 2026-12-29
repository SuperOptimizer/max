"""rowst.py ID: rule 1b of WITNESS1667: the rows measure on the team's map laid on our strip, blocks of 7.5 cm"""
import os,sys,json,numpy as np; sys.path[:0]=[os.path.expanduser("~")+"/max-wt/atlas/tools/atlas"]; from rows import rows; from scipy import ndimage as ndi
N=sys.argv[1]; J=json.load(open(f"new/{N}/d/strip.json")); H,W,um=J["h"],J["w"],J["um"]; cm=8e-4*um; P=np.load(f"strips/{N}/team/theirs.npy"); z=8*um/18.724
for c in range(0,W-300,round(7.5/cm)):
    v=np.where(P[60:H-60,c:c+round(7.5/cm)]>0,P[60:H-60,c:c+round(7.5/cm)]/255.,np.nan).astype("f4"); k=np.isfinite(v); a=k.sum()*cm*cm
    if a<15: continue
    v=np.repeat(np.repeat(v,4,0),4,1); k=np.isfinite(v); r=np.flatnonzero(k.any(1)); q=rows(v[r[0]:r[-1]+1],2*um); print("%.1f cm, %.0f cm2:"%(c*cm,a),"%.2f mm, chance %.3f"%(q["mm"],q["chance"]) if q else "-",flush=True)
