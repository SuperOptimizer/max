"""gapsrc.py LIST SRC NET=DIR..: the unseen pair's cells by the hand that labelled them (SRC/wb-air.zarr: Warner and Bodill; SRC/n306-air.zarr: Chen; 0306B's rest: de Meij), each net's score of that hand's ink against all blank papyrus and against its own block's; errors paired by blocks of 4.4 mm
-> cells.npz: place, class, what each net says (0-255) for every labelled cell"""
import sys,os,json,numpy as np; sys.path.insert(0,"/root/maxg/tools"); sys.path.insert(0,"/root/maxg/tools/ph1"); from unseen import place; from zr import read; from multiprocessing import Pool
lst,src=sys.argv[1:3]; NET=[a.split("=") for a in sys.argv[3:]]; rim=32; NM=["ink: Warner-Bodill","ink: Chen","ink: de Meij","ink: 0343","blank: Chen","blank: other hands","blank: 0343","blank by place"]
def lab_at(z,lo,hi,q):
    sh=json.load(open(z+"/.zarray"))["shape"]; i=np.maximum(lo,0); e=np.minimum(hi,sh); L=np.zeros(hi-lo,np.uint8); L[tuple(slice(x,y) for x,y in zip(i-lo,e-lo))]=read(z,*i,*(e-i)); return L[q[:,0],q[:,1],q[:,2]]
def one(j):
    n,k,l=j; ct,lab,at,p,c,A=place(l,rim); s=ct.rstrip("/").removesuffix("/0").split("/")[-1]; g=np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+at; q=np.floor(g@A[:,:3].T+A[:,3]+.5).astype(int).reshape(-1,3); lo=q.min(0); hi=q.max(0)+1; q-=lo
    L=lab_at(lab,lo,hi,q); w=np.nonzero(L)[0]; v=[np.fromfile(f"{d}/{s}/{k}.0.0.u8",np.uint8).reshape((256,)*3)[(slice(rim,-rim),)*3].ravel()[w] for _,d in NET]; ok=np.all([x>0 for x in v],0); w=w[ok]; v=[x[ok] for x in v]; L=L[w]; q=q[w]
    ink=L>127; bl=(L==1)|((L>2)&(L<14)); C=np.where(L==2,7,255).astype(np.uint8)
    if "0343" in lab: C[ink]=3; C[bl]=6
    else:
        a=lab_at(f"{src}/wb-air.zarr",lo,hi,q); b=lab_at(f"{src}/n306-air.zarr",lo,hi,q); C[ink]=np.where(a[ink]>127,0,np.where(b[ink]>127,1,2)); C[bl]=np.where((b[bl]>0)&(b[bl]<14)&(b[bl]!=2),4,5)
    m=C<8; return np.full(m.sum(),n,np.int32),C[m],np.stack([x[m] for x in v],1),np.repeat(at[None],1,0),w[m].astype(np.int32)
def auc(p,q): p,q=p.astype(float),q.astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
if __name__=="__main__":
    K={}; J=[]
    for n,l in enumerate(open(lst)): s=l.split()[4]; k=K.get(s,0); K[s]=k+1; J.append((n,k,l))
    with Pool(4) as p: R=p.map(one,J,4)
    n,C,V,at,cell=[np.concatenate(x) for x in zip(*R)]; np.savez("cells.npz",n=n,C=C,V=V,at=at,cell=cell); N=len(J); G=np.unique(at//512,axis=0,return_inverse=True)[1].ravel(); 
    H=np.zeros((len(NET),8,G.max()+1,256)); [np.add.at(H,(i,C,G[n],V[:,i]),1) for i in range(len(NET))]; r=np.random.default_rng(1)
    for nm,bs,ks in (("0306B",(4,5),(0,1,2)),("0306B, Chen's blank alone",(4,),(0,1,2)),("0343",(6,),(3,))):
        g=np.nonzero(H[0][list(bs)+list(ks)].sum((0,2)))[0]; W=np.stack([np.bincount(r.integers(0,len(g),len(g)),minlength=len(g)) for _ in range(1000)]).astype(float); B=H[:,list(bs)].sum(1)[:,g]; print(nm,"blank %d cells in %d blocks"%(B[0].sum(),(B[0].sum(1)>0).sum()))
        for k in list(ks)+([-1] if len(ks)>1 else []):
            P=(H[:,k] if k>=0 else H[:,list(ks)].sum(1))[:,g]; s=[auc(P[i].sum(0),B[i].sum(0)) for i in range(len(NET))]; e=[auc(W@P[i],W@B[i]) for i in range(len(NET))]
            print("   %-20s %8d cells, %2d blocks "%(NM[k] if k>=0 else "all ink",P[0].sum(),(P[0].sum(1)>0).sum())+"  ".join("%s %.3f+-%.3f"%(NET[i][0],s[i],e[i].std()) for i in range(len(NET)))+"   "+"  ".join("%s less %s %+.3f+-%.3f"%(NET[i][0],NET[0][0],s[i]-s[0],(e[i]-e[0]).std()) for i in range(1,len(NET))))
