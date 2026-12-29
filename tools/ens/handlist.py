"""handlist.py LABEL.zarr SCAN UM DOWN OUT.lst [MIN 300]: scored places (first24 score, unseen.py) on a held-out hand label, as val.lst's: windows of 1024^3 voxels of 2.4 um whose cores (192 cells of 9.6 um a side) tile the labelled ground, each cell once; the grid's start is the one of 24 tried that needs the fewest windows.
LABEL: u8 on the scan brought down DOWN times (ink over 127, blank 1 to 13, 2 blank by place). For judging alone: the ground is in the forbidden table"""
import json,os,sys,numpy as np; from numcodecs import get_codec
lab,scan,um,down,out=sys.argv[1:6]; D=int(down); MIN=int(sys.argv[6]) if len(sys.argv)>6 else 300; J=json.load(open(lab+"/.zarray")); C=get_codec(J["compressor"]); n=np.array(J["chunks"]); P=[]; I=[]; assert abs(float(um)*D/9.6-1)<.01
for f in sorted(os.listdir(lab)):
    if f[0]==".": continue
    a=np.frombuffer(C.decode(open(f"{lab}/{f}","rb").read()),"u1").reshape(n); w=np.argwhere((a>0)&(a<14)&(a!=2)|(a>127)); P.append(w+np.array([int(v) for v in f.split(".")])*n); I.append(a[tuple(w.T)]>127)
P=np.concatenate(P); I=np.concatenate(I); r=np.random.default_rng(0); best=None; hi=np.array(J["shape"])
for t in range(24):
    o=r.integers(0,192,3); u=((P+o)//192)@np.array([1<<24,1<<12,1]); u,inv=np.unique(u,return_inverse=True); k=np.stack([u>>24,(u>>12)&4095,u&4095],1); c=np.bincount(inv.ravel())
    if best is None or (c>=MIN).sum()<best[0]: best=((c>=MIN).sum(),o,k,c,inv.ravel())
_,o,k,c,inv=best; g=c>=MIN; cs=k*192-o; z=D*cs-40*D; S=1024+64; ok=g&(z>=0).all(1)&(z+S<=hi*D).all(1); lab2=os.environ.get("LAB",lab); q=1/D; b=-(D-1)/2/D
open(out,"w",newline="\n").writelines("%d %d %d %d %s/0 - %s %s %g 0 0 %g 0 %g 0 %g 0 0 %g %g\n"%(*z[i],S,scan,um,lab2,q,b,q,b,q,b) for i in np.nonzero(ok)[0])
print(f"{ok.sum()} windows; ink {I.sum():,} blank {(~I).sum():,} voxels, in the windows {I[ok[inv]].sum():,} and {(~I)[ok[inv]].sum():,}; at an edge of the scan {int((g&~ok).sum())}; cores with ink {len(np.unique(inv[I&ok[inv]]))}")
