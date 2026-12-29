import numpy as np, json, pyarrow.parquet as pq
from scipy.spatial import cKDTree
H,W=map(int,open("new/1667/s.txt").read().split()[:2]); X=np.memmap("new/1667/s.xyz.f4","<f4","r",shape=(H,W,3)); G=np.memmap("new/1667/s.g.u8","u1","r",shape=(H,W))
Z=np.load("strips/verso/onstrip.npz"); O={}
def nrm(r,c):
    f=lambda a,b:np.array(X[np.clip(a,0,H-1),np.clip(b,0,W-1)]); d=(f(r+4,c)-f(r-4,c))[:,::-1]; e=(f(r,c+4)-f(r,c-4))[:,::-1]; n=np.cross(d,e)[:,::-1]; return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
for k in "RV":
    q=Z[k]; r,c=q[:,0].astype(int),q[:,1].astype(int); n=nrm(r,c); x=np.array(X[r,c])*2-.5; d=q[:,2:5]-x; al=(d*n).sum(1); la=np.sqrt(np.maximum((d**2).sum(1)-al**2,0)); m=np.isfinite(al)&(la<24); O[k]=(r[m],c[m],al[m],q[m,5]); print(k,m.mean(),np.percentile(al[m],[5,25,50,75,95]).round(1))
r,c,al,w=O["R"]; key=lambda r,c:(r//24)*100000+c//24
import collections
T=collections.defaultdict(list); 
for k,a,t in zip(key(r,c),al,w): 
    if abs(a)<4: T[k].append((t,a))
V=collections.defaultdict(list)
for k,a,t in zip(key(O["V"][0],O["V"][1]),O["V"][2],O["V"][3]): V[k].append((t,a))
res=[]
for k,v in T.items():
    if k not in V or len(v)<5: continue
    t=np.array(v); w0=np.median(t[:,0]); u=np.array(V[k]); s=u[u[:,0]==w0]
    if len(s)>=5: res.append((k//100000*24,k%100000*24,w0,np.median(t[t[:,0]==w0,1]),np.median(s[:,1])))
res=np.array(res); np.save("strips/verso/res.npy",res); th=res[:,4]-res[:,3]; print(len(res),"cells of 24 nodes (1.8 mm) with the written face on our strip and the back of the same turn; thickness in voxels",np.percentile(th,[5,10,25,50,75,90,95]).round(1),"share over 8:",(th>=8).mean().round(2),"negative",(th<0).mean().round(3)); print("front offset",np.percentile(res[:,3],[5,50,95]).round(1))
for (r0,c0) in ((576,6192),(528,6864),(576,5520),(528,7488),(576,4896)):
    m=(res[:,0]>=r0)&(res[:,0]<r0+576)&(res[:,1]>=c0)&(res[:,1]<c0+1152); print(r0,c0,m.sum(),np.percentile(th[m],[10,50,90]).round(1),"over 8:",(th[m]>=8).mean().round(2),"turns",np.unique(res[m,2]))
# labelled lines per place
x=(np.array(X[::4,::4])*2-.5); g=np.array(G[::4,::4])>=1; t=cKDTree(x[g]); rc=np.argwhere(g)*4; L=collections.defaultdict(list)
for b in pq.ParquetFile("~/labels/data/stos/stos_ink_labels.parquet").iter_batches(512):
    for i in range(b.num_rows):
        if b["scroll"][i].as_py()!="PHerc1667" or b["grown"][i].as_py(): continue
        a=np.array(b["points_zyx"][i].as_py(),"f4"); d,j=t.query((a-1.5)/4,distance_upper_bound=20); ok=np.isfinite(d)
        if ok.mean()>.5: L[b["label"][i].as_py()].append((*np.median(rc[j[ok]],0),len(a),b["scribble_id"][i].as_py()))
print({k:len(v) for k,v in L.items()}); json.dump(L,open("strips/verso/lines.json","w"),default=float)
for (r0,c0) in ((576,6192),(528,6864),(576,5520),(528,7488),(576,4896),(672,4742)):
    print(r0,c0,{k:sum(r0<=q[0]<r0+576 and c0<=q[1]<c0+1152 for q in v) for k,v in L.items()})
hb=np.array(json.load(open("strips/1667/hold.json"))); print(hb.shape); 
for (r0,c0) in ((576,6192),(528,6864),(576,5520),(528,7488),(576,4896)):
    y=np.array(X[r0:r0+576:8,c0:c0+1152:8])*2-.5; y=y.reshape(-1,3); print(r0,c0,"held-back boxes touch",np.any([((y>=b[:3])&(y<b[3:])).all(1) for b in hb],0).mean().round(3))
