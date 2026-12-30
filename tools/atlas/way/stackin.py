"""stackin.py ID SCROLL VOLUME UM: the loose sheets of a stack of layers (new/ID/in: sheets.tsv, SHEET-{x,y,z.tif,filled.png}, tools/frag/export.py's form: places in voxels, a point every 5) side by side as one strip for ink.py: new/ID/s.{xyz.f4,g.u8,txt} and blocks.tsv (where each sheet stands); each sheet stretched by one number a direction so that its nodes stand 8 voxels apart in the middle, 120 empty columns between two. Then the plan (both sides, maps only), the threshold to air, the box files and the list.
Rows run along z, columns along x: +n is the face towards large y, and seen from there the raster stands as a reader outside it sees it; from -n (small y) its columns run backwards. Grades: 90 as segmented 3, 170 weak band 2, 210 a guess 1 (carries the surface on, its answers are not kept)
FAR=1 or 2 (farstack.py, on a rented machine): 1 fetches the sheets from ash2txt and stops after the plan, with 60 pieces for the air threshold in new/ID/bits.npz; 2 makes the box files with the threshold AIR
In the environment, for a piece whose places are voxels of a finer scan: LEVEL (2: its level 2 is read, UM is that level's voxel, the places are divided by 4 first), SCANBASE (where its volumes lie). ROT degrees: each sheet is laid turned, so that the lines of writing, which run ROT degrees from its columns towards its rows, lie along the strip's columns. FACE=large_y: only that face is to be read (the job gets ONESIDE=1). FACE=core: the sheets of a rolled scroll, rows down z and columns as someone at the core sees them: only the face towards the core is to be read, and here it is checked that +n is that face"""
import os; FAR=os.environ.get("FAR","")
import sys,os,json,shutil,subprocess,re,numpy as np,tifffile; from PIL import Image; from scipy import ndimage as ndi
I,SC,VOL,UM=sys.argv[1:5]; H=os.path.expanduser("~").replace(chr(92),"/"); os.chdir(H+"/inkgen/atlas"); D=f"new/{I}"; M=H+"/max-wt/atlas/tools/atlas/"; W="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; SET=sys.argv[5]; F=f"{SC}/representations/predictions/ink/reader-v3-v4-studio-{SET}"
if FAR=="1" and not os.path.exists(D+"/in/whole"):   # (the sheets, straight from ash2txt)
    import urllib.request as U; from concurrent.futures import ThreadPoolExecutor as E; os.makedirs(D+"/in",exist_ok=True); g=lambda a:(lambda b:open(f"{D}/in/{a[1]}","wb").write(b))(U.urlopen(f"{W}{SC}/segments/{SET}/{a[0]}",timeout=120).read()); g(("sheets.tsv","sheets.tsv")); Q=[l.split("\t")[0] for l in open(D+"/in/sheets.tsv").read().split("\n")[1:] if l]
    with E(8) as e: n=sum(e.map(g,[(f"{s}/{a}",f"{s}-{a}") for s in Q for a in ("x.tif","y.tif","z.tif","filled.png")]))
    print(len(Q),"sheets fetched, %.0f MB"%(n/1e6)); open(D+"/in/whole","w").close()
LEVEL=int(os.environ.get("LEVEL","0")); ROT=float(os.environ.get("ROT","0")); FACE=os.environ.get("FACE",""); VB=os.environ.get("SCANBASE") or f"{W}{SC}/volumes"; assert FACE in ("","large_y","core"),FACE
S=[l.split("\t") for l in open(D+"/in/sheets.tsv").read().split("\n") if l]; k=S[0]; S=[dict(zip(k,v)) for v in S[1:]]; T=[]; G2={90:3,170:2,210:1}
if not os.path.exists(D+"/blocks.tsv"):
    for s in S:
        x=np.stack([tifffile.imread(f"{D}/in/{s['sheet']}-{a}.tif") for a in "zyx"],-1).astype("f4"); e=x[...,0]<0; x=(x+.5)/2**LEVEL-.5; x[e]=-1; p=np.array(Image.open(f"{D}/in/{s['sheet']}-filled.png")); assert p.shape==x.shape[:2]==(int(s["rows"]),int(s["cols"])),s; f=x[...,0]>=0; g=np.zeros(p.shape,"u1")
        for a,b in G2.items(): g[p==a]=b
        assert set(np.unique(p))<={0,40,90,170,210} and (f==(g>0)).mean()>.999,(s["sheet"],np.unique(p),(f==(g>0)).mean()); g[~f]=0; ok=g>1
        dc=np.linalg.norm(np.diff(x,axis=1),axis=2)[ok[:,1:]&ok[:,:-1]]; dr=np.linalg.norm(np.diff(x,axis=0),axis=2)[ok[1:]&ok[:-1]]; sc,sr=float(np.median(dc))/8,float(np.median(dr))/8
        h,w=p.shape; Y,X=int(h*sr),int(w*sc); ce,si=np.cos(np.radians(ROT)),np.sin(np.radians(ROT)); o=(0.,0.)
        if ROT:   # node (i, j) of the turned grid stands at o + i (ce, -si) + j (si, ce) of the stretched one: only as large as its papyrus
            a,b=np.nonzero(ok); a=a*sr; b=b*sc; i,j=a*ce-b*si,a*si+b*ce; Y,X=int(np.ptp(i))+3,int(np.ptp(j))+3; u,v=i.min()-1,j.min()-1; o=(u*ce+v*si,-u*si+v*ce)
        r,c=np.mgrid[:Y,:X]; r,c=(o[0]+r*ce+c*si)/sr,(o[1]-r*si+c*ce)/sc; y=np.stack([ndi.map_coordinates(np.where(f,x[...,i],0),(r,c),order=1) for i in range(3)],-1); inside=(r>=0)&(c>=0)&(r<=h-1)&(c<=w-1); q=inside*ndi.map_coordinates(f.astype("f4"),(r,c),order=1); n=g[np.clip(np.rint(r),0,h-1).astype(int),np.clip(np.rint(c),0,w-1).astype(int)]*(q>=.999); y[n==0]=np.nan; T.append(((y+.5)/2,n,sr,sc,*o))
    h=max(t[1].shape[0] for t in T); w=sum(t[1].shape[1]+120 for t in T)-120; x=np.full((h,w,3),np.nan,"f4"); g=np.zeros((h,w),"u1"); at=0; L=["sheet\tat\trows\tcols\tstretch_rows\tstretch_cols\torigin_row\torigin_col"]
    for s,(y,n,sr,sc,u,v) in zip(S,T): a,b=n.shape; x[:a,at:at+b]=y; g[:a,at:at+b]=n; L.append(f"{s['sheet']}\t{at}\t{a}\t{b}\t{sr:.5f}\t{sc:.5f}\t{u:.3f}\t{v:.3f}"); at+=b+120
    if FACE=="core":   # the core line, a height at a time, is where the normals meet (their sign does not matter for that); then every sheet's +n must point to it
        Q=[]
        for s,(y,n,*_) in zip(S,T):
            p=y[::12,::12]; a=y[12::12,::12][:len(p)-1,:-1]-p[:-1,:-1]; b=y[::12,12::12][:-1]-p[:-1,:-1]; v=np.cross(a[...,::-1],b[...,::-1])[...,:2]; q=p[:-1,:-1]; e=np.isfinite(v).all(-1)&np.isfinite(q).all(-1); v=v[e]/np.maximum(np.linalg.norm(v[e],axis=1,keepdims=True),1e-9); Q.append(np.c_[q[e][:,0],q[e][:,2],q[e][:,1],v,np.full(e.sum(),len(Q))])
        Q=np.concatenate(Q); m=[]
        for z in np.arange(Q[:,0].min(),Q[:,0].max()+1,250):
            q=Q[abs(Q[:,0]-z-125)<250]
            if len(q)<200: continue
            V=q[:,3:5]; A=np.eye(2)[None]-V[:,:,None]*V[:,None]; c=np.linalg.solve(A.sum(0),(A@q[:,1:3,None]).sum(0)[:,0])
            for _ in range(20): r=abs(((c-q[:,1:3])@np.array([[0,1],[-1,0]])*V).sum(1)); u=1/np.maximum(r,20); c=np.linalg.solve((A*u[:,None,None]).sum(0),(A@q[:,1:3,None]*u[:,None,None]).sum(0)[:,0])
            m.append((z+125,*c))
        m=np.array(m); c=np.c_[np.interp(Q[:,0],m[:,0],m[:,1]),np.interp(Q[:,0],m[:,0],m[:,2])]-Q[:,1:3]; k=(c*Q[:,3:5]).sum(1)>0; one=np.array([k[Q[:,5]==i].mean() for i in range(len(S)) if (Q[:,5]==i).any()]); print(f"core line at (x, y) {m[0,1:].round()} .. {m[-1,1:].round()}, half voxels; +n points to it on {100*k.mean():.1f} % of the ground, on more than half of the ground of {(one>.5).sum()} of {len(one)} sheets"); assert k.mean()>.9,"+n is not the face towards the core"
    x.tofile(D+"/s.xyz.f4"); g.tofile(D+"/s.g.u8"); open(D+"/s.txt","w").write(f"{h} {w}\n"); a=(8*float(UM)*1e-4)**2; print(len(T),"sheets, grid",h,w,"; cm2 of grade 3, 2, 1:",[round(float((g==v).sum()*a),1) for v in (3,2,1)],"; stretch rows %.3f..%.3f columns %.3f..%.3f"%(min(t[2] for t in T),max(t[2] for t in T),min(t[3] for t in T),max(t[3] for t in T))); open(D+"/blocks.tsv","w",newline="\n").write("\n".join(L)+"\n")
def run(*a,cwd=None):
    r=subprocess.run([sys.executable,*map(str,a)],capture_output=True,text=True,cwd=cwd,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
    if r.returncode: raise SystemExit(r.stdout[-500:]+r.stderr[-1500:])
    print(r.stdout.strip()[-700:],flush=True); return r.stdout
if FAR!="2": run(M+"strip.py","s","d",SC,f"{VB}/{VOL}/{LEVEL}",UM,"--core","+n","--known","--nolabels",cwd=D)
if FAR=="1":
    sys.path.insert(0,M); import strip; Z=strip.Strip(D+"/d"); P=json.load(open(D+"/d/plan.json")); q=[t for c in P for t in c["t"] if t["a"]>.2]; q=[q[int(k)] for k in np.random.default_rng(0).permutation(len(q))[:60]]; open(D+"/bits.npz","wb").write(strip.box(Z,[dict(P[0],t=q)])); print("PLANNED"); sys.exit()
if FAR=="2": air=int(os.environ["AIR"])
else: t=run("new/airt.py",D+"/d",60,D+"/air"); shutil.rmtree(D+"/air"); air=int(re.search(r"Otsu (\d+)",t).group(1))
assert 60<=air<=130,"an odd air threshold: look"
BX=os.environ.get("BOXDIR","boxes"); os.makedirs(D+"/pub/"+BX,exist_ok=True); run(M+"boxes.py",D+"/d",D+"/pub/"+BX,air,W+F+"/"+BX); os.replace(D+"/pub/pieces.txt",D+"/pieces.txt"); n=len(open(D+"/pieces.txt").readlines()); os.makedirs(f"strips/{I}/maps",exist_ok=True)
json.dump(dict(scroll=SC,part="whole",um=float(UM),air=air,set=SET,maps=F,**({"level":LEVEL} if LEVEL else {}),**({"boxes":BX} if BX!="boxes" else {}),**({"rot":ROT} if ROT else {}),**({"face":FACE} if FACE else {})),open(f"strips/{I}/spec.json","w"),indent=1); print(n,"boxes for",F)
