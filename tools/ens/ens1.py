# ens1.py: per set: cells of 128 voxels that hold inked nodes (in/cells/ens-SET.npy: z y x nodes), and per sheet the share of normals d_row x d_col that look to the centre of curvature (stripseg.inward) and how bent it is
import glob,os,sys,json,numpy as np,tifffile
from concurrent.futures import ProcessPoolExecutor
L=os.path.expanduser("~/labels/out/"); H=os.path.expanduser("~/ink/ph2/soft/")
SET={"P139r":("sh/sheets/P139",9.362),"P172":("sh/sheets/P172",7.91),"P172b":("sh/sheets/P172b",7.91),"P1667":(L+"sheets/P1667",9.596),"P9b":(L+"sheets/P9b",8.64),"P500":(L+"sheets/P500",9.362),"P1447":(L+"sheets/P1447",8.64),"P814":(L+"sheets/P814",9.362),
 "E0125":(L+"elig/sheets/E0125",9.362),"E0211":(L+"elig/sheets/E0211",9.362),"E0800":(L+"elig/sheets/E0800",8.64),"E0813":(L+"elig/sheets/E0813",9.362),**{f:("sh/sheets/"+f,8.139) for f in ("PHerc1585p","cass94snumero","PHerc1592p","PHerc1756p","PHerc0525","PHerc1482p")}}
def mesh(d): m=np.stack([tifffile.imread(f"{d}/{c}.tif").astype(np.float32) for c in "zyx"],-1); m[(m<=0).any(-1)]=np.nan; return m
def maps(s,k):
    f=(H+f"mm/{s}/{k}.npz") if s[0]=="P" or s[0]=="c" else H+f"k/small/{s}/{k}.npz"
    if not os.path.exists(f): return None
    q=np.load(f); return q if "full" in q.files else {"rev":np.where((q["v3r"]>0)&(q["v4r"]>0),(q["v3r"].astype(np.uint16)+q["v4r"]+1)//2,0).astype(np.uint8),"fwd":np.where((q["v3"]>0)&(q["v4"]>0),(q["v3"].astype(np.uint16)+q["v4"]+1)//2,0).astype(np.uint8)}
def one(a):
    s,k,d,um=a; q=maps(s,k)
    if q is None: return None
    m=mesh(f"{d}/{k}"); J=json.load(open(f"{d}/{k}/meta.json")); st=max(1,int(round(20*9/um/ (1/J["scale"][0]) ))) if 1/J["scale"][0]<15 else 1; v=q["rev"]; h,w=v.shape; H0,W0=m.shape[:2]
    i,j=np.meshgrid(np.arange(0,H0,st),np.arange(0,W0,st),indexing="ij"); on=v[np.minimum(((i+.5)*h/H0).astype(int),h-1),np.minimum(((j+.5)*w/W0).astype(int),w-1)]>0; p=m[::st,::st]; ok=np.isfinite(p).all(-1)&on; step=st/J["scale"][0]
    if ok.sum()<20: return None
    from scipy import ndimage as ndi
    g=np.isfinite(p).all(-1); z=np.nan_to_num(p); W=np.maximum(ndi.gaussian_filter(g.astype(float),2),1e-3); z=np.stack([ndi.gaussian_filter(z[...,c],2)/W for c in range(3)],-1); n=np.cross(np.gradient(z,axis=0),np.gradient(z,axis=1)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9); e=ndi.binary_erosion(g,iterations=3)&ok
    if e.sum()<50: inw,ang=np.nan,0.
    else:
        P,M=z[e],n[e]; u=M[:,1:]/np.maximum(np.linalg.norm(M[:,1:],axis=1,keepdims=True),1e-9); A=np.eye(2)[None]-u[:,:,None]*u[:,None]; c=np.linalg.solve(A.sum(0)+1e-6*np.eye(2),(A@P[:,1:,None]).sum(0))[:,0]; inw=float((((c-P[:,1:])*u).sum(1)>0).mean()); mu=u.mean(0); ang=float(np.degrees(2*np.arccos(min(1,np.linalg.norm(mu)))))   # spread of the normals
    c,t=np.unique((p[ok]//128).astype(int),axis=0,return_counts=True); return s,k,c,t*(step*um/9.362)**2/ (20*20),ok.sum()*(step*um*1e-4)**2,inw,ang,float((v[v>0].astype(float)-1).mean()/254),float((q["fwd"][q["fwd"]>0].astype(float)-1).mean()/254),float((v>128).sum()/max((v>0).sum(),1)),float((q["fwd"]>128).sum()/max((q["fwd"]>0).sum(),1)),tuple(np.nanmin(p[ok],0)),tuple(np.nanmax(p[ok],0)),(h/H0,w/W0,1/J["scale"][0]*um/9.362/2)
if __name__=="__main__":
    J=[]; os.makedirs("cells",exist_ok=True)
    for s in (sys.argv[1:] or SET): d,um=SET[s]; d=d if ":" in d else H+d; J+=[(s,k,d,um) for k in sorted(os.listdir(d)) if k[0]=="s" and os.path.isdir(f"{d}/{k}")]
    D={}; F=open("sheets-ens.tsv","a")
    with ProcessPoolExecutor(8) as e:
        for r in e.map(one,J,chunksize=2):
            if r is None: continue
            s,k,c,t,a,inw,ang,pr,pf,ir,iff,lo,hi,px=r; x=D.setdefault(s,[{},0,0,[]]); x[1]+=1; x[2]+=a; x[3].append((k,a,inw,ang,ir,iff,lo,hi,px)); F.write("\t".join([s,k,"%.2f"%a,"%.3f"%inw,"%.1f"%ang,"%.4f"%pr,"%.4f"%pf,"%.4f"%ir,"%.4f"%iff])+"\n")
            for u,n in zip(map(tuple,c),t): x[0][u]=x[0].get(u,0)+n
    for s,x in D.items():
        K=np.array([[*u,n] for u,n in x[0].items()]); K=K[K[:,3]>=10*.5]; np.save(f"cells/ens-{s}.npy",K); b=[y for y in x[3] if y[3]>=15 and np.isfinite(y[2])]; A=np.array([y[1] for y in b] or [0]); I=np.array([y[2] for y in b] or [0])
        print("%-14s %3d sheets %7.1f cm2, %5d cells; bent >15 deg %3d (%.0f cm2): inward %.2f by area, sheets over .5: %d; z %.0f..%.0f px %s"%(s,x[1],x[2],len(K),len(b),A.sum(),(A*I).sum()/max(A.sum(),1e-9),(I>.5).sum(),min(y[6][0] for y in x[3]),max(y[7][0] for y in x[3]),"%.2f %.2f %.2f"%x[3][0][8]),flush=True)
