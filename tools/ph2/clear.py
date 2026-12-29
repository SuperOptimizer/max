"""clear.py MIX.lst MIX.boxes OUT.lst: the windows whose whole block (first24 reads it: window, stretch and rim) stays 2.5 mm clear of every held-out box, in its scan's voxels and in its labels', by first24's own rule (clear_of); the others are left out and
counted by scan. windows.py lays the windows themselves clear, match.py shifts them a little and the block is some 60 voxels wider.
A scan of 2.2 um asks for boxes of 1264 where 2.4 um wants 1168, and all fine boxes go up in one size: with 1264 the step of a labelled window does not fit the card (32.3 GB). Its boxes are cut to 1168; the window then spans 1 to 7 % less there"""
import sys,collections,numpy as np
B=[l.split() for l in open(sys.argv[2]) if l.strip() and l[0]!="#"]; B=[(np.array(b[:6],float),float(b[6]),b[7]) for b in B if len(b)==8]; by=collections.defaultdict(list)
def near(lo,hi,p):
    if p not in by and p!="-": by[p]=[(v,u) for v,u,n in B if n in p]
    return any((lo<v[3:]+2500/u).all() and (hi>v[:3]-2500/u).all() for v,u in by.get(p,()))
out=[]; gone=collections.Counter(); n=small=0
for l in open(sys.argv[1]):
    w=l.split(); n+=1; o=np.array(w[:3],float); d=float(w[3]); bad=near(o,o+d,w[4])
    if len(w)==20 and not bad: A=np.array(w[8:],float).reshape(3,4); p=A[:,:3]*o; q=p+A[:,:3]*d; bad=near(A[:,3]+np.minimum(p,q).sum(1),A[:,3]+np.maximum(p,q).sum(1),w[7])
    if bad: gone[w[4].split("/")[-2][:14]+" "+(w[7].split("/")[-1] if len(w)>7 else "")]+=1
    else:
        if 1168<d<1300: k=int(d-1168)//4*2; w[:4]=[str(int(v)+k) for v in o]+["1168"]; l=" ".join(w)+"\n"; small+=1
        out.append(l)
open(sys.argv[3],"w").writelines(out); print(f"{len(out)} of {n} windows clear; left out:",dict(gone),f"; {small} boxes cut to 1168")
