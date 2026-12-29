# cmpthin.py NAME OLD [N]: the thin volume against the old, published one: N chunks by lot (and the whole list of chunks); every voxel equal, or old ink over 71 that is now 0
import sys,json,os,io,glob,urllib.request,numpy as np; sys.path[:0]=["/root/dn/max/tools","/root/dn/max/tools/atlas"]
import ct as A; from zr import read; from concurrent.futures import ProcessPoolExecutor
n,old=sys.argv[1:3]; N=int(sys.argv[3]) if len(sys.argv)>3 else 1500; O=f"/root/dn/thin/out/{n}"; U=f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc{n}/representations/predictions/ink/dense-3d-reader-v3-v4-studio-max-unroll-{old}/"
H=lambda u: urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"python"}),timeout=600).read()
v=os.path.basename(glob.glob(O+"/*.zarr")[0]); a=np.load(O+"/counts.npz"); b=np.load(io.BytesIO(H(U+"counts.npz"))); ka={tuple(x) for x in a["k"].tolist()}; kb={tuple(x) for x in b["k"].tolist()}; print(n,"chunks new",len(ka),"old",len(kb),"only new",len(ka-kb),"only old",len(kb-ka)); s=lambda z: z["n"].sum((0,2,3,4)).astype(int); print("   papyrus with a word, ink over half, air: new",s(a),"old",s(b))
C=sorted(ka&kb); C=[C[i] for i in np.random.default_rng(1).permutation(len(C))[:N]]; d=f"/root/dn/thin/old{n}"; A.get(U+v+"/0",d,np.array(C),32)
def one(c):
    x=np.asarray(read(O+"/"+v+"/0",*(int(q)*128 for q in c),128,128,128)); y=np.asarray(read(d,*(int(q)*128 for q in c),128,128,128)); e=x!=y; g=e&(y>71)&(x==0); return np.array([e.sum(),g.sum(),(y>71).sum(),((y>71)&(x>71)).sum(),(y>2).sum(),(y==1).sum(),(x==1).sum()],"i8")
if __name__=="__main__":
    with ProcessPoolExecutor(32) as e: R=np.array(list(e.map(one,C,chunksize=4)))
    t=R.sum(0); print(f"   {len(C)} chunks read: voxels that differ {t[0]}, of them old ink over .276 now 0: {t[1]}, OTHERS {t[0]-t[1]}; old ink over .276 {t[2]}, of it kept {t[3]/t[2]:.3f}; blank old {t[5]} new {t[6]}")
