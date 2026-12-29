"""toppts.py UNROLL.map BAR LABDIR OUT.npz UM [PART .2]: the judge "taught below, read above": the ground of an unwrapped scroll whose z lies at BAR or over, grade 2 and 3, where the teachers' volumes LABDIR/*-zZ-yY-xX.zarr (1 + 254 p) hold something; points two each way as turnjudge.py's (which scores them), turn = the piece of the strip (by 20,000 columns from the core). Left out: what the scan does not show (air), ground held back or claimed by two places (hold, two), boxes OUT=JSON (z0 y0 x0 z1 y1 x1, voxels), and RIM (3 mm) round every crop of the lists PAST that reaches over BAR on SCANS=scan:scale,.. (that scan's voxels times scale are these). BAR may be LO-HI: a slab of it. IN=1 with RIM=0: the other way round, only ground inside those crops (the taught twin of the judge). PART: that share of the places of 4.8 mm, by lot (seed 139, the same place always gets the same lot, so that more boxes add places and keep the old). OUT.lst: blocks of 192 for infer"""
import sys,os,re,json,glob,numpy as np; sys.path[:0]=["/root/r0211","/root/maxn/tools/ens"]
from scipy.spatial import cKDTree
F,LAB,OUT,UM=sys.argv[1],sys.argv[3],sys.argv[4],float(sys.argv[5]); BAR,END=(float(v) for v in (sys.argv[2]+"-1e9").split("-")[:2]); IN="IN" in os.environ; PART=float(sys.argv[6]) if len(sys.argv)>6 else .2
import numcodecs.zstd as Z
f=open(F,"rb"); J=json.loads(f.readline()); h,w,B=J["h"],J["w"],J["block"]; un=lambda n: np.frombuffer(Z.decompress(f.read(n)),"u1"); V=sorted(v for v in glob.glob(LAB+"/*-z*-y*-x*[0-9].zarr") if re.search(r"-x\d+\.zarr$",v)); org=np.array([[int(v[1:]) for v in os.path.basename(x)[:-5].split("-")[-3:]] for x in V])
X=np.full((h,w,3),np.nan,"f4")
for i,n in enumerate(J["xyz"]):
    q=un(n).reshape(4,-1).T.copy().view("<i4").reshape(h,-1,3); q=np.cumsum(np.cumsum(q,0,dtype="i4"),1,dtype="i4"); X[:,i*B:i*B+q.shape[1]]=np.where((q!=0).any(2,keepdims=True),q/J["scale"],np.nan)*2-.5
M={}
for e,n in J["maps"].items():
    if e in ("g","air","hold","two"): M[e]=un(n).reshape(h,w)
    else: f.seek(n,1)
print("layers",list(M),h,"x",w); G=(M["g"]>=2)&np.isfinite(X[...,0])&(X[...,0]>=BAR+8)&(X[...,0]<END-8)
for e in ("air","hold","two"): G&=e not in M or M[e]==0
r=np.flatnonzero(G.any(1)); r0=max(r[0]-1,0); X,G=X[r0:],G[r0:]; near=np.zeros(G.shape,bool); y=X[G]
k=np.zeros(len(y),bool)
for o in org: k|=((y>o-700)&(y<o+1536+700)).all(1)
near[G]=k; G&=near; print("nodes near the boxes that are there: %d, %.1f cm2"%(G.sum(),G.sum()*(8*UM*1e-4)**2))
q=G[:-1,:-1]&G[1:,:-1]&G[:-1,1:]&G[1:,1:]; rr,cc=np.nonzero(q); lot=np.random.default_rng(139).random((h//64+1,w//64+1)); s=lot[(rr+r0)//64,cc//64]<PART; rr,cc=rr[s],cc[s]
at=lambda a,b: X[a,b].astype(np.float64)
du=(at(rr+1,cc)-at(rr,cc)+at(rr+1,cc+1)-at(rr,cc+1))/2; dv=(at(rr,cc+1)-at(rr,cc)+at(rr+1,cc+1)-at(rr+1,cc))/2; n=np.cross(dv,du); l=np.linalg.norm(n,axis=1); ok=(l>16)&(np.linalg.norm(du,axis=1)<16)&(np.linalg.norm(dv,axis=1)<16); rr,cc,n=rr[ok],cc[ok],n[ok]/l[ok,None]; P=[];N=[];R=[]
for i,j in ((0,0),(0,1),(1,0),(1,1)):
    u,v=.25+.5*i,.25+.5*j; P.append((at(rr,cc)*(1-u)+at(rr+1,cc)*u)*(1-v)+(at(rr,cc+1)*(1-u)+at(rr+1,cc+1)*u)*v); N.append(n); R.append(np.stack([rr+r0+u,cc+v],1))
P,N,R=np.concatenate(P),np.concatenate(N),np.concatenate(R); keep=np.ones(len(P),bool)
if os.environ.get("OUT"):
    b=np.array(json.load(open(os.environ["OUT"])),float)
    for x in b: keep&=~((P>=x[:3])&(P<=x[3:])).all(1)
    print("in boxes to leave out: %.1f cm2"%((~keep).sum()*(4*UM*1e-4)**2))
C=set(); RM=0 if IN else float(os.environ.get("RIM","3000"))/UM   # (a crop that ends under BAR may lie within the rim all the same)
for a in os.environ.get("PAST","").split(","):
    if not a: continue
    for L in open(a):
        t=L.split()
        for sc in os.environ["SCANS"].split(","):
            s,m=sc.split(":"); m=float(m)
            if len(t)>7 and "/"+s in t[4] and (float(t[0])+int(t[3]))*m>BAR-RM and float(t[0])*m<END+RM: C.add(tuple(np.round([*(np.array(t[:3],float)*m),int(t[3])*m],1)))
rim=float(os.environ.get("RIM","3000"))/UM; z=np.zeros(len(P),bool)
if IN:   # (many crops: by cells of 4 voxels, those wholly inside a crop)
    W=np.zeros((np.ceil(P.max(0)/4)+2).astype(int),bool)
    for c in C: a=np.ceil(np.maximum(c[:3],0)/np.float64(4)).astype(int); b=np.floor((np.array(c[:3])+c[3])/4).astype(int); W[a[0]:b[0],a[1]:b[1],a[2]:b[2]]=True
    k=np.floor(P/4).astype(int); z=W[k[:,0],k[:,1],k[:,2]]; del W,k
elif len(C)>200:   # (many: by cells of 4 voxels, those that a crop with its rim touches)
    o=P.min(0)-8; W=np.zeros((np.ceil((P.max(0)-o)/4)+2).astype(int),bool)
    for c in C:
        a=np.floor((np.array(c[:3])-rim-o)/4).astype(int); b=np.ceil((np.array(c[:3])+c[3]+rim-o)/4).astype(int)+1
        if (b>0).all() and (a<W.shape).all(): W[tuple(slice(max(x,0),y) for x,y in zip(a,b))]=True
    k=np.floor((P-o)/4).astype(int); z=W[k[:,0],k[:,1],k[:,2]]; del W,k
else:
    for c in C: a=np.array(c[:3]); z|=((P>=a-rim)&(P<=a+c[3]+rim)).all(1)
print(len(C),"taught crops there, in them or %.0f voxels round them %.1f cm2,"%(rim,(z&keep).sum()*(4*UM*1e-4)**2),"only these stay" if IN else "left out"); keep&=z if IN else ~z; P,N,R=P[keep],N[keep],R[keep]
from turnjudge_sample import sample
t=np.zeros(len(P),np.uint8)
for v,lo in zip(V,org):
    m=np.flatnonzero(((P>lo-700)&(P<lo+1536+700)).all(1))
    for d in (-1,0,1):
        if len(m): x=sample(v,P[m]+d*N[m])[0]; t[m]=np.maximum(t[m],np.where(x==2,1,x))
k=t>0; P,N,R,t=P[k],N[k],R[k],t[k]; C=np.unique(np.concatenate([np.floor((P+d*N)/192).astype(int) for d in (-5,0,5)]),axis=0); np.savetxt(OUT[:-4]+".lst",C,"%d"); np.savez_compressed(OUT,P=P.astype("f4"),n=N.astype("f4"),t=t,turn=(R[:,1]//20000).astype("u1"),rc=R.astype("f4"),new=np.zeros(len(P),bool))
print(len(P),"points, %.1f cm2 on %d places; over .5 of the raw mean %.3f; %d blocks to read"%(len(P)*(4*UM*1e-4)**2,len(np.unique(R//64,axis=0)),(t>128).mean(),len(C)))
