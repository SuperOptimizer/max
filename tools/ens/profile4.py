"""profile4.py NAME ..: at which depth of the sheet does a net mark ink? Paris 4's four held-out boxes (native labels; maps /root/ph1/ev/NAME that ev.sh left), read along the normal: + is outwards, the sheet's brightest line lies at about -1, the half-fall to the gap, its face, at about +2; voxels of 9.6 um
PROFILE: share over .5 of the blank and of the ink points by depth, and where the ink's share is largest. Since 28 December with every look: the dense labels, 40 um deep from the face, had moved the net's ink into the middle of the sheet, and its false ink with it
DEEP: blank over .5, mean over -3 .. 0, against the net CONTROL (c0): the bound for thin labels is 1.5 times
OWN DEPTH: AUC as judged (largest within 2 of the label's face) and at the depth and width where the net itself reads best, chosen on two boxes and read on the other two, both ways round: how much of a loss is the reading and not the net"""
import os,sys,numpy as np; sys.path[:0]=["/root/ph/tools"]
from p4h import *
O={l.split("\t")[0]:np.array(list(map(float,l.split("\t")[1:4]))) for l in open("/root/ph/data/p4h-boxes.tsv")}; T=np.arange(-10,10.01,.5); F=[surf(f"/root/p4h/b{k}/p4h-b{k}") for k in range(4)]; N=[a for a in sys.argv[1:] if os.path.isdir("/root/ph1/ev/"+a)]; S=np.arange(-6,7); C=os.environ.get("CONTROL","c0"); G={}
print("PROFILE4 depth        "+" ".join("%5d"%t for t in S)+"   ink's peak")
for a in N:
    D=[]
    for k,(pos,nrm,ink) in enumerate(F):
        q=O[f"b{k}"]+pos*R; lo=np.maximum(np.floor(q.min(0)).astype(int)-14,0); hi=np.ceil(q.max(0)).astype(int)+14; v=read(f"/root/ph1/ev/{a}",*lo,*(hi-lo)).astype(np.float32); D.append(np.stack([tri(v,q-lo+t*R*nrm) for t in T],1))
    P={}
    for w,z in (("blank",False),("ink",True)):
        x=100*np.mean(np.concatenate([d[f[2]==z] for d,f in zip(D,F)])>127,0); P[w]=x; print("PROFILE4 %-6s %-6s "%(a,w)+" ".join("%5.1f"%x[int(2*(t+10))] for t in S)+("   %+.1f"%T[8:33][x[8:33].argmax()] if z else ""))
    G[a]=P["blank"][(T>=-3)&(T<=0)].mean(); L=[(c,h) for h in (0,1,2,4) for c in np.arange(-4,4.1,.5)]; J=lambda K,c,h: (np.concatenate([D[k][:,np.abs(T-c)<=h].max(1) for k in K]),np.concatenate([F[k][2] for k in K])); u=lambda K,c,h: auc_ap(*J(K,c,h))[0]; r=[]; M=[]; fix=[]
    for K,H in (((0,2),(1,3)),((1,3),(0,2))): b=max(L,key=lambda e: u(K,*e)); v,y=J(H,*b); r.append((b,auc_ap(v,y)[0],100*(v[y]>127).mean(),100*(v[~y]>127).mean())); v,y=J(H,0,2); fix.append((auc_ap(v,y)[0],100*(v[y]>127).mean(),100*(v[~y]>127).mean()))
    m,f=np.mean([x[1:] for x in r],0),np.mean(fix,0); print("OWNDEPTH4 %-6s as judged AUC %.3f, ink over .5 %.1f, blank %.1f; at its own depth %s: AUC %.3f, ink %.1f, blank %.1f"%(a,*f," and ".join("%+.1f (+-%g)"%x[0] for x in r),*m),flush=True)
for a in N: print("DEEP4 %-6s blank over .5 at -3 to 0: %.1f %%"%(a,G[a])+(", %.2f times %s's"%(G[a]/G[C],C) if C in G else ""))
