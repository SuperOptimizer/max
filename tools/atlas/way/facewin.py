"""facewin.py ID URL_OF_MAPS OUT CM0:CM1 TOP0:TOP1: on a machine, beside ct.py, strip.py, zr.py and OUT.json (facewin.py list writes it at home): the scan over a window of a strip, as the nets get it: 25 layers one voxel apart along the normal, 8 pixels a node, from the box files on ash2txt. OUT.npy [25][h][w] u1 (12: the surface; above it: nearer the core), OUT.g.npy the grades by node
facewin.py list ID OUT.json CM0:CM1 TOP0:TOP1: at home, the boxes and pieces of the window"""
import os,sys,json,io,urllib.request,numpy as np
if sys.argv[1]=="list":
    I,O=sys.argv[2:4]; a,b,t,u=[float(v) for q in sys.argv[4:6] for v in q.split(":")]; J=json.load(open(f"new/{I}/d/strip.json")); n8=8*J["um"]*1e-4; B={}
    for c in json.load(open(f"new/{I}/d/plan.json")):
        for p in c["t"]:
            r,q=divmod(p["row"],10**6)
            if q+92>a/n8 and q<b/n8 and r<u/n8 and r+92>t/n8: B.setdefault(c["box"],[]).append(p["row"])
    json.dump(dict(boxes=B,um=J["um"],scan=J["scan"],core=J["core"],r=[int(t/n8),int(u/n8)],c=[int(a/n8),int(b/n8)]),open(O,"w")); print(len(B),"boxes",sum(map(len,B.values())),"pieces",{k:J[k] for k in ("um","core","h","w")}); sys.exit()
from scipy import ndimage as ndi; from concurrent.futures import ThreadPoolExecutor
import ct,strip; from zr import read
I,U,O=sys.argv[1:4]; J=json.load(open(O+".json")); (r0,r1),(c0,c1)=J["r"],J["c"]; h,w=r1-r0+2,c1-c0+2; X=np.full((h,w,3),np.nan,"f4"); G=np.zeros((h,w),"u1")
def one(b):
    f=f"{O}/{b}.npz"
    if not os.path.exists(f): d=urllib.request.urlopen(urllib.request.Request(f"{U}/boxes/{b}.npz",headers={"User-Agent":"python"}),timeout=300).read(); open(f+".t","wb").write(d); os.replace(f+".t",f)
    return b
os.makedirs(O,exist_ok=True)
with ThreadPoolExecutor(3) as e: list(e.map(one,J["boxes"]))
for b,R in J["boxes"].items():
    L,_=strip.unbox(open(f"{O}/{b}.npz","rb").read(),f"{O}/{b}")
    for k in R:
        z=np.load(f"{O}/{b}/pieces/{k}.npz"); r,c=divmod(k,10**6); r-=r0; c-=c0; n=z["x"].shape[0]; a,b_=max(r,0),min(r+n,h); p,q=max(c,0),min(c+n,w)
        if a<b_ and p<q: s=np.s_[a-r:b_-r,p-c:q-c]; x=z["x"][s]; g=z["g"][s]&3; m=np.isfinite(x[...,0])&(g>=G[a:b_,p:q]); X[a:b_,p:q][m]=x[m]; G[a:b_,p:q][m]=g[m]
ok=np.isfinite(X[...,0]); print("nodes",X.shape,"there %.2f, grade 2 and more %.2f"%(ok.mean(),(G>=2).mean()),flush=True); np.save(O+".g.npy",G)
i=ndi.distance_transform_edt(~ok,return_distances=False,return_indices=True); X=X[tuple(i)]*2.-.5; d=O+"/ct"; u=ct.url(J["scan"]); sh,ch,_=ct.meta(u,d); T=160; H_,W_=(h-1)*8,(w-1)*8; Y=np.zeros((25,H_,W_),"u1"); sg=-1 if J["core"].startswith("-") else 1; S=[]; hh=np.arange(-12,13)
for y in range(0,H_,T):
    for x in range(0,W_,T):
        yy=np.arange(max(y-16,0),min(y+T+16,H_)); xx=np.arange(max(x-16,0),min(x+T+16,W_))
        if not ok[yy[0]//8:yy[-1]//8+2,xx[0]//8:xx[-1]//8+2].any(): continue
        e=np.meshgrid(yy/8,xx/8,indexing="ij"); v=np.stack([ndi.map_coordinates(X[...,q],e,order=1) for q in range(3)],-1); N=np.cross(np.gradient(v,axis=0),np.gradient(v,axis=1)); N=np.stack([ndi.gaussian_filter(N[...,q],6) for q in range(3)],-1); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9; k=np.s_[y-yy[0]:y-yy[0]+min(T,H_-y),x-xx[0]:x-xx[0]+min(T,W_-x)]; S.append((y,x,v[k].astype("f4"),(sg*N[k]).astype("f4")))
K=set()
for y,x,v,N in S:
    for z in (-12,-4,4,12): K|=set(map(tuple,np.unique(((v+N*z)[::4,::4].reshape(-1,3)//ch).astype(int),axis=0).tolist())); 
print(len(S),"tiles;",len(K),"pieces of the scan",flush=True); assert len(K)<=int(os.environ.get("MAXP","12000")); print("fetched",ct.get(u,d,sorted(K),threads=4),"%.0f MB"%(ct.GOT[1]/1e6),flush=True)
def lay(q):
    y,x,v,N=q; lo=np.floor((v-14).reshape(-1,3).min(0)).astype(int).clip(0); hi=np.minimum(np.ceil((v+14).reshape(-1,3).max(0)).astype(int)+1,sh)
    if np.prod((hi-lo).astype(float))>4e8: return 0
    V=read(d,*map(int,lo),*map(int,hi-lo)); Y[:,y:y+v.shape[0],x:x+v.shape[1]]=np.stack([ndi.map_coordinates(V,[*np.moveaxis(v+N*z-lo,-1,0)],order=1) for z in hh]); return 1
with ThreadPoolExecutor(8) as e: print("tiles laid",sum(e.map(lay,S)),"of",len(S),flush=True)
np.save(O+".npy",Y); print("DONE",Y.shape,flush=True)
