"""labat.py ID SCROLL LABEL.zarr ..: where on a laid strip do labels of the old 9 um scan lie? Every 4th node of trusted or likely ground is carried vctomo -> old scan and looked up 3 under to 2 over the surface; cm2 of ink and blank by box of the plan"""
import os,sys,glob,json,numcodecs,numpy as np
os.chdir(os.path.expanduser("~/inkgen/atlas")); i,S=sys.argv[1:3]; F=glob.glob(f"{os.path.expanduser('~')}/ink/ph1/va/repo/transforms/{S}/*/transform.json"); assert len(F)==1; T=json.load(open(F[0])); A=np.vstack([np.array(T["transformation_matrix"])[:3],[0,0,0,1]])
h,w=map(int,open(f"new/{i}/s.txt").read().split()[:2]); X=np.memmap(f"new/{i}/s.xyz.f4","<f4","r",shape=(h,w,3)); G=np.memmap(f"new/{i}/s.g.u8","u1","r",shape=(h,w)); J=json.load(open(f"new/{i}/d/strip.json")); a=(4*8*J["um"]*1e-4)**2; B={}
for c in json.load(open(f"new/{i}/d/plan.json")):
    for t in c["t"]: B[divmod(t["row"],1000000)]=c["name"].rsplit("-",1)[0]
def vol(d,p):
    Z=json.load(open(d+"/.zarray")); C=numcodecs.get_codec(Z["compressor"]); k=np.rint(p).astype(np.int64); c=k//128; key=c@np.array([1<<40,1<<20,1]); o=np.argsort(key,kind="stable"); st=np.r_[np.unique(key[o],return_index=True)[1],len(o)]; out=np.zeros(len(p),np.uint8)
    for x,y in zip(st[:-1],st[1:]):
        I=o[x:y]; e=c[I[0]]; f=d+"/"+".".join(map(str,e))
        if os.path.exists(f): out[I]=np.frombuffer(C.decode(open(f,"rb").read()),np.uint8).reshape(128,128,128)[tuple((k[I]-e*128).T)]
    return out
for d in sys.argv[3:]:
    R={}; tot=np.zeros(2); keep=[]
    for c in range(0,w-4,2048):
        P=np.array(X[2:h-1:4,c+2:min(c+2048,w-1):4],"f8")*2-.5; U=np.array(X[3:h:4,c+2:min(c+2048,w-1):4],"f8")*2-.5; V=np.array(X[2:h-1:4,c+3:min(c+2049,w):4],"f8")*2-.5; g=np.array(G[2:h-1:4,c+2:min(c+2048,w-1):4])>=2; N=np.cross(V-P,U-P); N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-6); g&=np.isfinite(P).all(-1)&np.isfinite(N).all(-1); r,q=np.nonzero(g); P,N=P[g],N[g]
        to=lambda p:(np.c_[p[:,::-1],np.ones(len(p))]@A.T)[:,:3][:,::-1]; L=np.stack([vol(d,to(P+k*N)) for k in range(-3,3)]); ink=(L>127).any(0); bl=((L>0)&(L!=2)).any(0)&~ink; tot+=[ink.sum()*a,bl.sum()*a]; m=ink|bl; keep.append(np.c_[r[m]*4+2,q[m]*4+2+c,ink[m]])
    K=np.concatenate(keep); print(d.split("/")[-1],"on the strip: ink %.2f cm2, blank %.2f cm2"%tuple(tot))
    for y,x,v in K:
        b=B.get(((y-6)//80*80,(x-6)//80*80)); R.setdefault(b,[0,0])[1-int(v)]+=a
    for b,v in sorted(R.items(),key=lambda t:-min(t[1])-.1*sum(t[1]))[:6]: print("   ",b,"ink %.2f blank %.2f"%tuple(v))
    np.save(f"strips/{i}/lab-{d.split('/')[-1]}.npy",K)
