"""the Studio set of 0814 without what lies within 8 voxels of 46527's labels: set/pherc0814-studio.zarr -> set/pherc0814-studio-x46527.zarr (and -c8);
cut46527.py write IN.zarr OUT.zarr for others"""
import glob,os,sys,numpy as np
from scipy import ndimage as ndi
sys.path.insert(0,"tools"); import labels3d as L
B=128; A=(sys.argv[2] if len(sys.argv)>2 else "set/pherc0814-studio.zarr")+"/"; OUT=sys.argv[3][:-5] if len(sys.argv)>3 else "set/pherc0814-studio-x46527"; S="set/pherc0814-46527.zarr/"; r=lambda p:L.un(open(p,"rb").read()); key=lambda f:tuple(int(t) for t in os.path.basename(f).split("."))
s={key(f):r(f)>0 for f in glob.glob(S+"*.*.*")}; T={key(f):open(f,"rb").read() for f in glob.glob(A+"*.*.*")}; cut=[0,0,0]; D={}
for k in list(T):
    near=[(i,j,l) for i in(-1,0,1) for j in(-1,0,1) for l in(-1,0,1) if (k[0]+i,k[1]+j,k[2]+l) in s]
    if not near: continue
    g=np.zeros((144,)*3,bool)
    for d in near:
        q=s[tuple(a+b for a,b in zip(k,d))]; o=[slice(max(0,8+128*t),min(144,8+128*t+128)) for t in d]; i=[slice(v.start-8-128*t,v.stop-8-128*t) for v,t in zip(o,d)]; g[tuple(o)]|=q[tuple(i)]
    g=(ndi.distance_transform_edt(~g)<=8)[8:-8,8:-8,8:-8]; v=L.un(T[k]); m=g&(v>0)
    if m.any(): cut[0]+=int((v[m]>127).sum()); cut[1]+=int((v[m]==1).sum()); cut[2]+=int((v[m]==2).sum()); v[m]=0; D[k]=v
if len(sys.argv)<2: print("would cut ink, blank, by place",cut,"in",len(D),"chunks"); raise SystemExit
sh=tuple(__import__("json").load(open(A+".zarray"))["shape"]); 
for k,v in D.items(): T[k]=L.Z.encode(v.tobytes())
T={k:v for k,v in T.items() if k not in D or D[k].any()}; L.write(OUT+".zarr",sh,T,B); C={}
for k,b in T.items(): c=tuple(t//8 for t in k); w=tuple(slice(16*(t%8),16*(t%8)+16) for t in k); C.setdefault(c,np.zeros((B,)*3,np.uint8))[w]=L.un(b).reshape(16,8,16,8,16,8).max((1,3,5))
import json; n=json.load(open(A[:-6]+"-c8.zarr/.zarray"))["shape"]; L.write(OUT+"-c8.zarr",tuple(n),C,B); t=[0,0,0]
for b in T.values(): v=L.un(b); t[0]+=int((v>127).sum()); t[1]+=int(((v>0)&(v<128)&(v!=2)).sum()); t[2]+=int((v==2).sum())
print("cut",cut,"left ink, blank, by place",t)
