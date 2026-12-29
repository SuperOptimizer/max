"""whyr.py at LIST DIR: what infer --at reads: DIR/SCAN.at (a window's first cell in the scan's voxels) and DIR/scans.tsv (scan's path, um, name); whyr.py rec LIST DIR OUT.bin: first24's records from infer --raw's windows DIR/NAME/; whyr.py table LIST A.bin B.bin ..: by label volume and scan, each net's score, ink and blank over .5, ink at 5 % of the blank"""
import sys,os,numpy as np; sys.path.insert(0,"/root/max/tools/ph1"); sys.path.insert(0,"/root/max/tools"); from unseen import D,auc,at5,place
from zr import read
import json
def groups(lst): 
    G={}
    for l in open(lst): t=l.split(); G.setdefault((t[4],t[7]),[]).append(l)
    return G
def nm(ct): p=ct.rstrip("/").removesuffix("/0").split("/"); return p[-1] if p[-1]!="ct.zarr" else p[-2]
def rec1(j):
    l,f,gi=j; rim=32
    if not os.path.exists(f): return None
    ct,lab,at,p,c,A=place(l,rim); a=np.fromfile(f,np.uint8).reshape((256,)*3)[(slice(rim,256-rim),)*3]; m=len(c); v=np.clip(256/(1+np.exp(-(a.astype(np.float32)-128)/16)),0,255).astype(np.uint8)
    X=[A[:,i].astype(np.float32)[None]*(c+at[i]).astype(np.float32)[:,None] for i in range(3)]; q=np.floor(X[0][:,None,None]+X[1][None,:,None]+X[2][None,None]+A[:,3].astype(np.float32)+.5).astype(np.int32).reshape(-1,3); lo=q.min(0); hi=q.max(0)+1
    sh=json.load(open(lab+"/.zarray"))["shape"]; i=np.maximum(lo,0); e=np.minimum(hi,sh); L=np.zeros(hi-lo,np.uint8); L[tuple(slice(x,y) for x,y in zip(i-lo,e-lo))]=read(lab,*i,*(e-i)); q-=lo; L=np.where(a>0,L[q[:,0],q[:,1],q[:,2]].reshape(v.shape),0)
    r=np.zeros((),D); r["item"]=gi; r["at"]=at
    for k,w in enumerate((L>127,(L==1)|((L>2)&(L<14)),L==2)): r["h"][k]=np.bincount(v[w],minlength=256)
    return r
if sys.argv[1]=="at":
    _,_,lst,d=sys.argv; os.makedirs(d,exist_ok=True); S={}
    for l in open(lst):
        ct,_,at,_,c,_=place(l,0); um=float(l.split()[6]); S.setdefault((ct,um),[]).append(at+c[0])
    f=open(d+"/scans.tsv","w")
    for (ct,um),v in S.items(): n=nm(ct); open(f"{d}/{n}.at","w").write("".join("%.4f %.4f %.4f\n"%tuple(x) for x in v)); f.write(f"{ct}\t{um}\t{n}\n")
elif sys.argv[1]=="rec":
    from multiprocessing import Pool
    _,_,lst,d,out=sys.argv; K={}; J=[]; G=[]; rim=32
    for l in open(lst):
        t=l.split(); n=nm(t[4]); k=K.get(n,0); K[n]=k+1
        if t[7] not in G: G.append(t[7])
        J.append((l,f"{d}/{n}/{k}.0.0.u8",G.index(t[7])))
    with Pool(14) as p: R=[r for r in p.imap(rec1,J) if r is not None]
    np.array(R,D).tofile(out); print(out,len(R),"of",len(J))
else:
    lst=sys.argv[2]; X=[np.fromfile(f,D) for f in sys.argv[3:]]; X=[x[x["item"]<1000] for x in X]; key={}
    for l in open(lst): t=l.split(); key[tuple(int(v)+32 for v in t[:3])]=(t[7].split("/")[-1][:-5],nm(t[4])[:22])
    T=[]
    for g in sorted(set(key.values())):
        row=[]
        for x in X:
            m=np.array([key.get(tuple(a))==g for a in x["at"]]); h=x["h"][m].sum(0); w=np.random.default_rng(1).integers(0,m.sum(),(500,m.sum())); b=x["h"][m][w].sum(1); row.append([m.sum(),auc(h[0],h[1]),auc(b[:,0],b[:,1]).std(),100*h[0,128:].sum()/max(h[0].sum(),1),100*h[1,128:].sum()/max(h[1].sum(),1),100*at5(h[0],h[1])])
        T.append(row); print("%-22s %-22s %3d"%(*g,row[0][0]),"  ".join("%.3f+-%.3f %5.1f/%4.1f %5.1f"%tuple(r[1:]) for r in row))
    T=np.array(T,float); print("%-49s"%"mean","  ".join("%.3f        %5.1f/%4.1f %5.1f"%tuple(T[:,i,[1,3,4,5]].mean(0)) for i in range(T.shape[1])))
