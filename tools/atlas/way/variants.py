"""variants.py make ID JOB | look ID JOB OUT: places of a strip read in other ways, to see what raises the strokes. strips/ID/JOB.json: {"scans": {NAME: {"scan": link, "to": 3 x 4 matrix x y z from the strip's scan (or a file with transformation_matrix), "bar": z}}, "sets": [{"places": {NAME: [left cm, right cm, top row, bottom row]}, "ways": [..], "both": [..]}], "names": {WAY: folder it is written to}, "air": the scan's threshold, if strips/ID/spec.json has none}
A way is made of parts joined by +: base; a scan's name; inN, outN (the surface N voxels towards the core or away from it, along its smoothed normal); mir (columns the other way), flip (rows the other way), half (pieces and windows laid half a piece further on both ways); far (read from the side away from the core); back (the surface moved to the sheet's back: "back" in JOB.json names a file with back, voxels along d_row x d_col from the strip's nodes, and at, its rows and columns; where it knows none the ground is context only); rot (turned by 90 degrees, last). Ways in "both" are read on the outer side too. "without": a file of boxes of the scan (z0 y0 x0 z1 y1 x1, voxels) whose ground is context only, in every way.
make: new/ID-JOB/: a box a place and way as files for the cards, pieces-a.txt and pieces-b.txt (two runs: core at -n, core at +n), priv.tar (for the private store; its boxes are unpacked in CARD's folder), both.txt (the job's BOTH). No label volumes.
look: OUT/WAY/PLACE.parquet from new/ID-JOB/maps: a row a file, top and left on the raster of the strip's own maps, v3_core, v4_core, st_core (.._outer), mask; and mean8 where a set has the eight ways of mir, flip and half"""
import os; HOME=os.path.expanduser("~").replace(chr(92),"/")
import glob,hashlib,json,shutil,subprocess,sys,tarfile,numpy as np; from concurrent.futures import ThreadPoolExecutor; from scipy import ndimage as ndi
os.chdir(HOME+"/inkgen/atlas"); M=HOME+"/max-wt/atlas/tools/atlas/"; sys.path[:0]=[M,M+".."]; Y=sys.executable; PAD=20; CARD="file:///root/atlas/priv/boxes/"; EIGHT=["base","mir","flip","mir+flip","half","mir+half","flip+half","mir+flip+half"]
def load(i,job): J=json.load(open(f"new/{i}/d/strip.json")); T=json.load(open(f"strips/{i}/{job}.json")); return J,T,f"new/{i}-{job}",8*J["um"]/9.362
def bn(T,v): return T.get("box",{}).get(v,v.replace('+','_'))   # a way's name in the box files and maps ("box" in JOB.json)
def layer(i,e,h,w):
    f=f"new/{i}/s.{e}."+("f4" if e=="xyz" else "u8")
    return np.memmap(f,"f4" if e=="xyz" else "u1","r",shape=(h,w,3) if e=="xyz" else (h,w)) if os.path.exists(f) else np.load(f"strips/{i}/geo/s.{e}.npy",mmap_mode="r")
def region(p,J,f,half):
    """rows and columns of the strip for a place: whole steps of 80 nodes, corners where the strip's raster has nearly a whole pixel (then maps are laid back without blurring)"""
    cm=8e-4*J["um"]; q=(p[2],p[3],round(p[1]/cm),round(p[0]/cm)); o=[]
    for a,b,n in ((q[0],q[1],J["h"]),(q[2],q[3],J["w"])):
        w=lambda v: abs(v*f-round(v*f)); s=a-PAD-(40 if half else 0); s=max(0,s); s=min(range(max(0,s-12),s+1),key=w); m=80*int(np.ceil((b+PAD-s-12)/80))+12; m=min(m,n-s); o+=[s,s+m]
    return o,q
def normal(X):
    """[h, w, 3] z y x: d_row x d_col in x y z, smoothed over 2 nodes, steps to another turn left out"""
    k=np.isfinite(X[...,0]); f=lambda a: ndi.gaussian_filter(a.astype("f8"),2,truncate=3); D=[]
    for ax in (0,1):
        d=np.zeros(X.shape,"f8"); e=np.diff(np.nan_to_num(X),axis=ax); q=(slice(-1),slice(None)) if ax==0 else (slice(None),slice(-1)); r=(slice(1,None),slice(None)) if ax==0 else (slice(None),slice(1,None)); m=k[q]&k[r]&(np.linalg.norm(e,axis=-1)<12); e[~m]=0; g=np.zeros(k.shape); d[q]=e; g[q]=m; W=np.maximum(f(g),1e-6); D.append(np.stack([f(d[...,j])/W for j in range(3)],-1))
    n=np.cross(D[0][...,::-1],D[1][...,::-1])[...,::-1]; return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
def one(a):
    import strip
    i,job,pn,p,v,air=a; J,T,N,f=load(i,job); K=v.split("+"); b=f"{J['scroll']}-{bn(T,v)}-{pn}"; F=f"{N}/boxes/{b}."
    if os.path.exists(F+"json") and json.load(open(F+"json"))["place"]==list(p):   # made before
        q=open(F+"npz","rb").read(); L=json.loads(np.load(F+"npz")["plan"].tobytes()); return b,hashlib.sha256(q).hexdigest(),len(q),len(L),sum(len(c["t"]) for c in L),sum(t["a"] for c in L for t in c["t"])*.76
    h,w=J["h"],J["w"]; (r0,r1,c0,c1),_=region(p,J,f,"half" in K); x=np.array(layer(i,"xyz",h,w)[r0:r1,c0:c1]); G={e:np.array(layer(i,e,h,w)[r0:r1,c0:c1]) for e in ("g","grit")}; s=1. if J["core"]=="+n" else -1.; core,scan,bar=J["core"],J["scan"],J.get("bar")
    if T.get("without"):
        z=np.nan_to_num(x,nan=-9)*2-.5; w_=np.zeros(z.shape[:2],bool)
        for q in json.load(open(T["without"])): w_|=((z>=q[:3])&(z<q[3:])).all(-1)
        G["g"]=np.where(w_,np.minimum(G["g"],1),G["g"])
    for k in K:
        if k[:2]=="in" or k[:3]=="out": x=x+normal(x).astype("f4")*(s*(float(k[2:]) if k[:2]=="in" else -float(k[3:]))/2)
        elif k in T["scans"]:
            q=T["scans"][k]; scan=q["scan"]; bar=q.get("bar",bar); B=q.get("to")
            if B: B=np.array(json.load(open(B))["transformation_matrix"] if isinstance(B,str) else B)[:3]; z=(x.astype("f8")*2-.5)[...,::-1]; x=(((z@B[:,:3].T+B[:,3])[...,::-1]+.5)/2).astype("f4")
        elif k=="back":   # (the direction is the strip's own, before any turning)
            q=np.load(T["back"]); a0,a1,b0,b1=q["at"]; o=np.full(x.shape[:2],np.nan,"f4"); y0,y1,x0,x1=max(r0,a0),min(r1,a1),max(c0,b0),min(c1,b1); o[y0-r0:y1-r0,x0-c0:x1-c0]=q["back"][y0-a0:y1-a0,x0-b0:x1-b0]; e=~np.isfinite(o); G["g"]=np.where(e,np.minimum(G["g"],1),G["g"]); j=ndi.distance_transform_edt(e,return_distances=False,return_indices=True); o=ndi.gaussian_filter(o[tuple(j)],1.5); x=x+normal(x).astype("f4")*(o[...,None]/2)
        elif k=="far": core="+n" if core=="-n" else "-n"
        elif k not in ("base","mir","flip","half","rot"): raise SystemExit("no such way: "+k)
    if "mir" in K: x=x[:,::-1]; G={e:g[:,::-1] for e,g in G.items()}
    if "flip" in K: x=x[::-1]; G={e:g[::-1] for e,g in G.items()}
    if ("mir" in K)!=("flip" in K): core="+n" if core=="-n" else "-n"
    if "rot" in K: x=np.rot90(x).copy(); G={e:np.rot90(g).copy() for e,g in G.items()}
    d=f"{N}/d/{pn}-{v}"; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); np.ascontiguousarray(x,"<f4").tofile(d+"/s.xyz.f4"); [np.ascontiguousarray(g).tofile(f"{d}/s.{e}.u8") for e,g in G.items()]; open(d+"/s.txt","w").write(f"{x.shape[0]} {x.shape[1]} 0 0 4.0\n")
    z=subprocess.run([Y,M+"strip.py",d+"/s",d,J["scroll"],scan,str(J["um"]),"--core",core,*(["--bar",str(bar)] if bar else []),"--known","--jobs","2"],capture_output=True,text=True); assert z.returncode==0,(d,z.stdout[-300:],z.stderr[-500:])
    t=[t for c in json.load(open(d+"/plan.json")) for t in c["t"]]; t.sort(key=lambda t:(t["row"]%1000000,t["row"])); [q.update(box=b,lab=False,id=b+q["id"][len(J["scroll"]):]) for q in t]; assert bar is None or max(q["top"] for q in t)<bar-8,"over the bar"
    n=-(-len(t)//64); C=[dict(name=f"{b}-{j:02d}",box=b,t=[t[a] for a in q.tolist()]) for j,q in enumerate(np.array_split(np.arange(len(t)),n))]; q=strip.box(strip.Strip(d),C,{J["scroll"]:air}); open(f"{N}/boxes/{b}.npz","wb").write(q); json.dump(dict(at=[r0,r1,c0,c1],place=p,way=K),open(f"{N}/boxes/{b}.json","w")); shutil.rmtree(d); return b,hashlib.sha256(q).hexdigest(),len(q),n,len(t),sum(q["a"] for q in t)*.76
def join(N,out,f,bar):
    """the boxes of a run lie side by side on one strip (serve.py takes one strip a run and files pieces by row and column): two groups, core at -n and at +n; each box's first column goes into its .json. The lowest bar counts for all"""
    G={}
    for b,*_ in out: z=dict(np.load(f"{N}/boxes/{b}.npz")); G.setdefault(json.loads(z["strip"].tobytes())["core"],[]).append((b,z))
    R=[]
    for core,B in sorted(G.items()):
        c=0; h=0; O=[]; S0=json.loads(B[0][1]["strip"].tobytes())["scan"]
        for b,z in B:
            J=json.loads(z["strip"].tobytes()); c=min(range(c,c+400),key=lambda v:(abs(v*f-round(v*f))>.01,v)); O.append(c); c+=J["w"]+20; h=max(h,J["h"])
        os.makedirs(f"{N}/joined",exist_ok=True)
        for (b,z),o in zip(B,O):
            J=json.loads(z["strip"].tobytes()); J.update(h=h,w=c,bar=bar); L=json.loads(z["plan"].tobytes())
            for q in L:
                for t in q["t"]: t["row"]+=o; assert t["row"]%1000000<c
            J["scan"]=S0   # (each piece names its own scan; this one is only written into label volumes, and there are none)
            z.update(rows=z["rows"]+o,plan=np.frombuffer(json.dumps(L).encode(),"u1"),strip=np.frombuffer(json.dumps(J).encode(),"u1")); np.savez_compressed(f"{N}/joined/{b}.npz",**z); e=json.load(open(f"{N}/boxes/{b}.json")); e["first"]=o; json.dump(e,open(f"{N}/boxes/{b}.json","w")); q=open(f"{N}/joined/{b}.npz","rb").read(); R.append((core,b,hashlib.sha256(q).hexdigest(),len(q),len(L),max(t["top"] for q in L for t in q["t"])))
    return R
def make(i,job):
    J,T,N,f=load(i,job); [os.makedirs(N+k,exist_ok=True) for k in ("/d","/boxes","/maps")]; air=T["air"] if "air" in T else json.load(open(f"strips/{i}/spec.json"))["air"]; W=[(i,job,n,p,v,air) for s in T["sets"] for v in s["ways"] for n,p in s["places"].items()]
    with ThreadPoolExecutor(6) as e: out=list(e.map(one,W))
    R=join(N,out,f,min([J["bar"] or 1e9]+[q.get("bar",1e9) for q in T["scans"].values()])) if J.get("bar") else join(N,out,f,None)
    for core,k in (("-n","a"),("+n","b")): open(f"{N}/pieces-{k}.txt","w",newline="\n").write("".join(f"{j:03d}-{b}\t{json.dumps(dict(url=CARD+b+'.npz',sha256=s,size=n))}\t{c}\n" for j,(_,b,s,n,c,_t) in enumerate(r for r in R if r[0]==core)))
    def clean(m): m.uid=m.gid=0; m.uname=m.gname=""; return m
    with tarfile.open(N+"/priv.tar","w") as t: [t.add(f"{N}/joined/{o[0]}.npz",f"boxes/{o[0]}.npz",filter=clean) for o in out]
    open(N+"/both.txt","w").write(",".join(f"{J['scroll']}-{bn(T,v)}-{n}" for s in T["sets"] for v in s.get("both",[]) for n in s["places"])); print(len(out),"boxes,",sum(o[4] for o in out),"pieces, %.0f cm2 with their rims, priv.tar %d bytes"%(sum(o[5] for o in out),os.path.getsize(N+"/priv.tar")))
def look(i,job,O):
    import pyarrow as pa, pyarrow.parquet as pq
    J,T,N,f=load(i,job); done=0
    for s in T["sets"]:
        for pn,p in s["places"].items():
            _,q=region(p,J,f,False); y0,y1,x0,x1=(round(v*f) for v in q); S={}
            for v in s["ways"]:
                b=f"{J['scroll']}-{bn(T,v)}-{pn}"; F=sorted(glob.glob(f"{N}/maps/{b}-*.parquet"))
                if not F: print(b,"not there"); continue
                e=json.load(open(f"{N}/boxes/{b}.json")); r0,r1,c0,c1=e["at"]; u=round(e.get("first",0)*f); H,W=round((r1-1-r0)*f)+1,round((c1-1-c0)*f)+1; A={}; ro="rot" in v.split("+"); H,W=(W,H) if ro else (H,W)
                for q_ in F:
                    t=pq.read_table(q_); C=[c for c in t.schema.names if c.endswith(("_core","_outer"))]
                    for r in t.to_pylist():
                        for c in C:
                            if not r[c]: continue
                            z=np.frombuffer(r[c],"u1").reshape(r["height"],r["width"]); o=A.setdefault(c,np.zeros((H+8,W+8),"u1"))[r["top"]:r["top"]+r["height"],r["left"]-u:r["left"]-u+r["width"]]; np.maximum(o,z[:o.shape[0],:o.shape[1]],out=o)
                K=v.split("+"); R={}
                for c,a in A.items():
                    a=a[:H,:W]; a=np.rot90(a,-1) if ro else a; a=a[:,::-1] if "mir" in K else a; a=a[::-1] if "flip" in K else a; z=np.zeros((y1-y0,x1-x0),"u1"); ty,tx=round(r0*f)-y0,round(c0*f)-x0; ya,xa=max(0,ty),max(0,tx); yb,xb=min(y1-y0,ty+a.shape[0]),min(x1-x0,tx+a.shape[1]); z[ya:yb,xa:xb]=a[ya-ty:yb-ty,xa-tx:xb-tx]; R[c]=z
                S[v]=R
            if all(v in S for v in EIGHT): S["mean8"]={c:np.where(np.min([S[v][c] for v in EIGHT],0)>0,np.rint(np.mean([S[v][c].astype("f4") for v in EIGHT],0)),0).astype("u1") for c in ("v3_core","v4_core","st_core")}
            for v,R in S.items():
                q=T.get("names",{}).get(v,v); os.makedirs(f"{O}/{q}",exist_ok=True); m=np.min([R[c] for c in ("v3_core","v4_core","st_core")],0)>0; pq.write_table(pa.Table.from_pylist([dict(id=f"{J['scroll']}-{pn}",grade=J["grade"],z=0,top=y0,left=x0,height=y1-y0,width=x1-x0,**{c:a.tobytes() for c,a in R.items()},mask=(m*2).astype("u1").tobytes())]),f"{O}/{q}/{pn}.parquet",compression="zstd",use_dictionary=False); done+=1
            if "base" in S: b=S["base"]; print(pn,{v:"%.3f"%np.corrcoef(*[sum(q[c].astype("f4") for c in ("v3_core","v4_core","st_core"))[k] for q in (b,R)])[0,1] for v,R in S.items() if v!="base" for k in [(np.min([b[c] for c in ("v3_core","v4_core","st_core")],0)>0)&(np.min([R[c] for c in ("v3_core","v4_core","st_core")],0)>0)]},flush=True)
    print(done,"files")
if __name__=="__main__": dict(make=make,look=look)[sys.argv[1]](*sys.argv[2:])
