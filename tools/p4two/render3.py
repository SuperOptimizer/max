"""render3.py R0 R1 C0 C1 OUT [STEP]: a patch of the mesh of w028-037 (rows and columns of its grid, a point every 20 voxels) in Paris 4's three scans and the ink map: OUT.npz: s78, s137, s1129 u8 [t][h][w], ink u8 [t][h][w]; t: 25 depths along the normal, 2 voxels (4.8 um) apart;
a pixel is STEP (2) voxels of 2.4 um. The other scans are read at the mended place (field.py)"""
import os,sys,time,importlib.util,numpy as np; sys.path.insert(0,"/root/two"); from field import Field; sys.path.insert(0,"/root/two/tools"); import volget; from volget import Vol; from concurrent.futures import ThreadPoolExecutor
sp=importlib.util.spec_from_file_location("vb","/root/two/tools/volget.py"); vb=importlib.util.module_from_spec(sp); sp.loader.exec_module(vb); vb.B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
MAP="PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1-fast-q1-c64-v0.3.2.vcd3d.zarr"; P="PHercParis4/volumes/"
r0,r1,c0,c1=map(int,sys.argv[1:5]); out=sys.argv[5]; st=int(sys.argv[6]) if len(sys.argv)>6 else 2; X=np.load("/root/two/seg/zyx.npy",mmap_mode="r"); a=np.array(X[r0-2:r1+3,c0-2:c1+3],float)
def up(f):   # the mesh between its points
    H=(r1-r0)*20//st; W=(c1-c0)*20//st; v=2+np.arange(H)*st/20; u=2+np.arange(W)*st/20; i=np.floor(v).astype(int); j=np.floor(u).astype(int); s=(v-i)[:,None,None]; t=(u-j)[None,:,None]; g=lambda p,q: f[i+p][:,j+q]
    return (1-s)*((1-t)*g(0,0)+t*g(0,1))+s*((1-t)*g(1,0)+t*g(1,1))
n=np.cross(np.gradient(a,axis=0),np.gradient(a,axis=1)); n/=np.linalg.norm(n,axis=2,keepdims=True)+1e-9; p=up(a); n=up(n); n/=np.linalg.norm(n,axis=2,keepdims=True); T=np.arange(-12,13)*2.
V=[("s78",Vol(P+"20260411134726-2.400um-0.2m-78keV-masked.zarr",0),lambda q:q),("ink",vb.Vol(MAP,0),lambda q:(q+.5)/2-.5)]
for k,nm,lv,f in (("s137","20260323153942-2.400um-0.2m-137keV-masked",0,"f137"),("s1129","20260608103018-1.129um-0.2m-78keV-masked",1,"f1")):
    if os.path.exists(f"/root/two/w/{f}.npz"): F=Field(f"/root/two/w/{f}.npz"); V.append((k,Vol(P+nm+".zarr",lv),(lambda q,F=F,m=2**lv:(F.to(q)+.5)/m-.5)))
def tri(v,q):
    lo=np.floor(q.min(0)).astype(int); d=np.ceil(q.max(0)).astype(int)+2-lo; b=v.box(lo,d).astype(np.float32); q=q-lo; i=np.floor(q).astype(int); t=q-i; o=0
    for e in np.ndindex(2,2,2): o=o+b[tuple((i+e).T)]*np.prod(np.where(e,t,1-t),1)
    return o
B=64; O={k:np.zeros((len(T),)+p.shape[:2],np.uint8) for k,_,_ in V}; J=[(m,y,x) for m in range(len(V)) for y in range(0,p.shape[0],B) for x in range(0,p.shape[1],B)]; t0=time.time()
def one(j):
    m,y,x=j; k,v,f=V[m]; q=p[y:y+B,x:x+B]; w=n[y:y+B,x:x+B]; z=(q[None]+T[:,None,None,None]*w[None]); O[k][:,y:y+B,x:x+B]=np.clip(tri(v,f(z.reshape(-1,3))).reshape(z.shape[:3])+.5,0,255)
with ThreadPoolExecutor(int(os.environ.get("JOBS","24"))) as E: list(E.map(one,J))
np.savez_compressed(out,**O); print("RENDERED",{k:float(v.mean().round(1)) for k,v in O.items()},p.shape,f"{(volget.GOT[0]+vb.GOT[0])/1e6:.0f} MB {time.time()-t0:.0f} s")
