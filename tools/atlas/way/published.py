"""published.py get|place ID SCANTIME [INKSCANTIME] [BY]: the team's published ink maps of a scroll's segments (open bucket: ink-detection/downsampled/*-2.399um-*SCANTIME-t2-*-ds8.jpg on mesh/*-on-SCANTIME-*-t2.tifxyz) laid on our strip by where their surfaces lie in the scan. INKSCANTIME: the scan the ink was read from, if not the mesh's; BY: transforms/SCROLL/BY of the organisers (NEW-to-OLD), if the strip was made on the newer scan and the meshes lie on the older. A segment without a small ink picture still gives its place.
get: strips/ID/team/SEG/{x,y,z}.tif, ink.jpg. place: strips/ID/team/theirs.npy (u8, a value a node: 0 none, else 1 + 254 p), seg.npy (number of the segment, from 1), list.tsv (segment, cm from the core, area on our strip, its share)"""
import os; HOME=os.path.expanduser("~").replace(chr(92),"/")
import sys,os,re,json,urllib.request,numpy as np; from concurrent.futures import ThreadPoolExecutor
W,N,ST=sys.argv[1:4]; IS=sys.argv[4] if len(sys.argv)>4 else ST; BY=sys.argv[5] if len(sys.argv)>5 else ""; J=json.load(open(f"new/{N}/d/strip.json")); SC=J["scroll"]; B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; D=f"strips/{N}/team/"; os.makedirs(D,exist_ok=True)
def ls(p,d=""):
    o=[]; t=""
    while 1:
        s=urllib.request.urlopen(B+f"?list-type=2&prefix={p}{'&delimiter=/' if d else ''}"+(f"&continuation-token={urllib.parse.quote(t,safe='')}" if t else ""),timeout=60).read().decode(); o+=re.findall(r"<Prefix>([^<]+)</Prefix></CommonPrefixes>" if d else r"<Key>([^<]+)</Key>",s); m=re.search(r"<NextContinuationToken>([^<]+)<",s)
        if not m: return o
        t=m.group(1)
def old(G,SC,BY):   # places z y x on the older scan (voxels of its finest level) as places on the newer
    if not BY: return G
    M=np.vstack([np.array(json.load(open(f"{HOME}/ink/ph1/va/repo/transforms/{SC}/{BY}/transform.json"))["transformation_matrix"]),[0,0,0,1]]); I=np.linalg.inv(M); return (np.concatenate([G[...,::-1],np.ones(G.shape[:-1]+(1,))],-1)@I.T)[...,:3][...,::-1]
def area(q,k):   # cm2 of the points q that stand on the raster at k
    Q=np.full(k.shape+(3,),np.nan); Q[k]=q; a,b=Q[1:,:-1]-Q[:-1,:-1],Q[:-1,1:]-Q[:-1,:-1]; return float(np.nansum(np.linalg.norm(np.cross(a,b),axis=-1)))*(J["um"]*1e-4)**2
if W=="get":
    S=ls(f"PHerc{SC[5:]}/segments/","/"); G=[]
    for s in S:
        n=s.rstrip("/").split("/")[-1]; assert re.fullmatch(r"[A-Za-z0-9._-]+",n); I=[k for k in ls(s+"ink-detection/downsampled/") if IS in k and k.endswith("ds8.jpg")]; M=[k for k in ls(s+"mesh/") if f"-on-{ST}-" in k and re.search(r"/[xyz]\.tif$",k)]; I2,M2=[k for k in I if "-t2-" in k],[k for k in M if "-t2." in k]
        if I2 and len(M2)==3: I,M=I2,M2
        else: I,M=[k for k in I if "-t2-" not in k],[k for k in M if "-t2." not in k]
        print(n,len(I),len(M),(I or ["-"])[-1].split("/")[-1],flush=True)
        if len(M)==3: os.makedirs(D+n,exist_ok=True); G+=[(k,D+n+"/"+k[-5:]) for k in M]+([(sorted(I)[-1],D+n+"/ink.jpg")] if I else [])
    with ThreadPoolExecutor(8) as e: list(e.map(lambda a: os.path.exists(a[1]) or urllib.request.urlretrieve(B+urllib.parse.quote(a[0]),a[1]),G))
    print(len(G),"files",sum(os.path.getsize(p) for _,p in G)//1000000,"MB")
elif W=="place":
    import tifffile; from PIL import Image; from scipy.spatial import cKDTree; Image.MAX_IMAGE_PIXELS=None; f=2**int(J["scan"][-1]); H,Wd=J["h"],J["w"]; X=np.memmap(f"new/{N}/s.xyz.f4","f4","r",shape=(H,Wd,3)); g=np.memmap(f"new/{N}/s.g.u8","u1","r",shape=(H,Wd)); cm=8e-4*J["um"]; P=np.zeros((H,Wd),"u1"); Q=np.zeros((H,Wd),"u1"); E=np.full((H,Wd),9.,"f4"); A=[]; V=[]
    for a in range(0,Wd,4000): x=np.array(X[:,a:a+4000])*2-.5; k=np.isfinite(x).all(-1)&(np.array(g[:,a:a+4000])>0); r,c=np.nonzero(k); A.append(np.stack([r,c+a],1).astype("i4")); V.append(x[k].astype("f4"))
    A,V=np.concatenate(A),np.concatenate(V); o=open(D+"list.tsv","w",newline="\n"); o.write("n\tsegment\tfrom_cm\tto_cm\tcm2_on_strip\tshare_of_segment\tmedian_um\n")
    for i,n in enumerate(sorted(d for d in os.listdir(D) if os.path.isdir(D+d))):
        G=np.stack([tifffile.imread(f"{D}{n}/{k}.tif") for k in "zyx"],-1).astype("f8"); ok=(G>0).all(-1); G[~ok]=np.nan; G=old(G,SC,BY); gh,gw=ok.shape; I=np.asarray(Image.open(f"{D}{n}/ink.jpg").convert("L")) if os.path.exists(f"{D}{n}/ink.jpg") else np.full((min(4*gh,16000),min(4*gw,60000)),1,"u1"); h,w=I.shape
        yy,xx=np.meshgrid(np.arange(0,h,2),np.arange(0,w,2),indexing="ij"); u,v=np.clip((yy+.5)*gh/h-.5,0,gh-1.001),np.clip((xx+.5)*gw/w-.5,0,gw-1.001); a,b=u.astype(int),v.astype(int); u=(u-a)[...,None]; v=(v-b)[...,None]; q=((G[a,b]*(1-u)+G[a+1,b]*u)*(1-v)+(G[a,b+1]*(1-u)+G[a+1,b+1]*u)*v+.5)/f-.5; k=np.isfinite(q).all(-1); p=I[yy[k],xx[k]]; q=q[k]; t=cKDTree(q); m=((V>=q.min(0)-9)&(V<=q.max(0)+9)).all(1); j=np.flatnonzero(m); d,e=t.query(V[j],distance_upper_bound=8,workers=8); z=np.isfinite(d); j,d,e=j[z],d[z],e[z]; r,c=A[j].T; b=d<E[r,c]; r,c,e,d=r[b],c[b],e[b],d[b]; P[r,c]=np.maximum(p[e],1); Q[r,c]=i+1; E[r,c]=d
        s=[i+1,n]+(["%.1f"%(np.quantile(c,.01)*cm),"%.1f"%(np.quantile(c,.99)*cm),"%.1f"%(len(c)*cm*cm),"%.2f"%(len(c)*cm*cm/area(q,k)),"%.0f"%(np.median(d)*J["um"])] if len(c) else ["-"]*5); print(*s,flush=True); o.write("\t".join(map(str,s))+"\n")
    np.save(D+"theirs.npy",P); np.save(D+"seg.npy",Q)
