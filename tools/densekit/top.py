# top.py NAME [FOLDER]: does any chunk with a word reach into the prize's third? (counts.npz against the bar, in layers of 16; the highest slice that holds a word is then read from the volume itself, in the chunks whose highest layer it is)
import sys,json,glob,os,time,numpy as np; sys.path[:0]=["/root/dn/max/tools","/root/dn/max/tools/atlas"]; n=sys.argv[1]; O=sys.argv[2] if len(sys.argv)>2 else "/root/dn/out/"+n; sys.argv=["x"]
import dense; bar=dense.S[n][5]; Z=np.load(O+"/counts.npz"); k=Z["k"]; w=Z["n"].sum(1).any((2,3)); hi=k[:,0]*128+16*(8-w[:,::-1].argmax(1)); hi[~w.any(1)]=0; t=int(hi.max()); print(n,"chunks",len(k),"topmost chunk ends at z",(int(k[:,0].max())+1)*128,"topmost layer of 16 with a word ends at",t,"bar",bar,flush=True)
from zr import read
v=glob.glob(O+"/*.zarr")[0]+"/0"; m=0; j=np.nonzero(k[:,0]==k[:,0].max())[0]; j=j[np.random.default_rng(0).permutation(len(j))[:40]]; j=np.union1d(j,np.nonzero(hi==t)[0][:40])
for c in k[j]:
    a=np.asarray(read(v,*(int(x)*128 for x in c),128,128,128)); z=np.flatnonzero((a>0).any((1,2))); m=max(m,int(c[0])*128+int(z.max())+1 if len(z) else 0)
print("highest slice with a word, in",len(j),"chunks read, ends at z",m,"| under the bar by %.2f mm"%((bar-max(t,m))*dense.S[n][3]/1000) if bar else "| no bar")
if m>t: raise SystemExit("THE COUNTS AND THE VOLUME DISAGREE")
if bar and max(m,t)>bar: raise SystemExit("REACHES INTO THE RESERVED THIRD")
print("TOPOK")
