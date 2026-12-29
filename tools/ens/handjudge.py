"""handjudge.py frag FOLDER A.zarr B.zarr: two nets' maps of a held-out piece in the p4h form (FOLDER/surf.bin, vol9.zarr; fragment 5) on its hand labels: A less B, the largest answer within 2 voxels along the normal, errors by pieces of 64^3 voxels (.6 mm)
handjudge.py sum A B VAL_A.bin VAL_B.bin P4.txt [W_A.bin W_B.bin FRAG.txt]: net A less net B on hand labels: PHerc0306B, 0343 (val.lst), Paris 4's boxes (p4pair.py B A); then their plain mean, the errors added as independent. With the last three also 1667's w029 (hand-w029.lst) and fragment 5: for the final net alone, once"""
import os,re,sys,numpy as np; H=os.path.dirname(os.path.abspath(__file__))
def auc(p,q): p,q=p.astype(float),q.astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
def pair(h):   # h: 2 nets x places x (ink, blank) x 256
    r=np.random.default_rng(1); G=h.shape[1]; W=np.stack([np.bincount(r.integers(0,G,G),minlength=G) for _ in range(2000)]); f=lambda k: auc(h[k].sum(0)[0],h[k].sum(0)[1]); g=lambda k: (lambda b: auc(b[:,0],b[:,1]))(np.tensordot(W,h[k],1)); ov=lambda k,i: 100*h[k][:,i,128:].sum()/max(h[k][:,i].sum(),1); return f(0),f(1),(g(0)-g(1)).std(),[ov(k,i) for i in (0,1) for k in (0,1)]
def line(n,x): print("%-12s A %.3f B %.3f  A less B %+.4f +- %.4f   ink over .5 %.1f / %.1f %%, blank %.1f / %.1f %%"%(n,x[0],x[1],x[0]-x[1],x[2],*x[3]))
if sys.argv[1]=="frag":
    sys.path[:0]=[H+"/..",H,"/root/maxn/tools"]; from p4h import surf,tri; import json,numcodecs
    d,a,b=sys.argv[2:5]; pos,nrm,ink=surf(d); at=(pos//64).astype(int); u,g=np.unique(at@np.array([1<<20,1<<10,1]),return_inverse=True); T=np.arange(-2,2.001,.25); h=[]
    def whole(p):
        J=json.load(open(p+"/.zarray")); C=numcodecs.get_codec(J["compressor"]) if J["compressor"] else None; n=J["chunks"]; s=J.get("dimension_separator","."); out=np.zeros([-(-x//c)*c for x,c in zip(J["shape"],n)],"u1"); m=0
        for k in np.ndindex(*(x//c for x,c in zip(out.shape,n))):
            f=p+"/"+s.join(map(str,k))
            if os.path.exists(f): v=open(f,"rb").read(); out[tuple(slice(i*c,(i+1)*c) for i,c in zip(k,n))]=np.frombuffer(C.decode(v) if C else v,"u1").reshape(n); m+=1
        assert m,p+" is empty"; return out
    for p in (a,b):
        V=np.pad(whole(p),8,mode="edge"); v=np.zeros(len(pos),"f4")
        for i in range(0,len(pos),400000): s=slice(i,i+400000); v[s]=np.max([tri(V,pos[s]+8+t*nrm[s]) for t in T],0)
        q=np.clip(v+.5,0,255).astype(int); h.append(np.stack([np.bincount(g[m]*256+q[m],minlength=len(u)*256).reshape(-1,256) for m in (ink,~ink)],1)); print(f"{p}: {100*(v==0).mean():.1f} % of the points not read")
    line("fragment5",pair(np.stack(h)))
else:
    a,b,va,vb,p4=sys.argv[2:7]; wa,wb,fr=sys.argv[7:10] if len(sys.argv)>7 else (None,)*3; D=np.dtype([("item","<i4"),("at","<i4",3),("h","<i4",(3,256))]); X=[]
    for names,fa,fb in ((("0306B","0343"),va,vb),)+(((("w029",),wa,wb),) if wa else ()):
        x,y=(np.sort(np.fromfile(f,D),order=["item","at"]) for f in (fa,fb)); assert len(x)==len(y) and (x["at"]==y["at"]).all(),"other places"
        for i,n in zip(np.unique(x["item"]),names): m=x["item"]==i; g=np.unique(x["at"][m]//512,axis=0,return_inverse=True)[1].ravel(); h=np.zeros((2,g.max()+1,3,256)); [np.add.at(h[k],g,z["h"][m]) for k,z in enumerate((x,y))]; r=pair(h[:,:,:2]); line(n,r); X.append((r[0]-r[1],r[2]))
    s=re.search(r"^score\s+([\d.]+)\s+([\d.]+)\s+([+-][\d.]+) \+- ([\d.]+)",open(p4).read(),re.M); print("%-12s A %s B %s  A less B %s +- %s"%("Paris4",s[2],s[1],s[3],s[4])); X.append((float(s[3]),float(s[4])))
    if fr: f=re.search(r"^fragment5.*less B ([+-][\d.]+) \+- ([\d.]+).*$",open(fr).read(),re.M); print(f[0]); X.append((float(f[1]),float(f[2])))
    X=np.array(X); print("HAND LABELS  %s less %s %+.4f +- %.4f, mean of %d"%(a,b,X[:,0].mean(),(X[:,1]**2).sum()**.5/len(X),len(X)))
