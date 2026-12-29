"""pack.py squeeze NAME.. | get [all|R|H] : the scans' pieces for faults.py in small shards that hold only the chunks asked for (volget's local shards keep their holes, and Windows keeps those on the disk).
squeeze: turns a scan's shards of volget's into small ones, in place, level by level. get: what every window of windows.tsv needs: a scan of 2.4 um its level 2, the others their level 0; and level 0 of the 2.4 um scans for the windows FINE names (a pattern, against "SET.WINDOW")
data/reserved.tsv is asked first, as volget does: a scan that is not there is refused, and no chunk that reaches the first barred z is requested"""
import sys,os,re,json,time,struct,glob,numpy as np,collections
from concurrent.futures import ThreadPoolExecutor as TP
T=os.path.abspath(__file__).replace("\\","/").rsplit("/",3)[0]; os.environ.setdefault("BOX",T+"/../out/box.exe"); os.environ.setdefault("MAXTOOLS",T); os.environ["CRUSTCT"]=os.getcwd()+"/ct"
sys.path.insert(0,T+"/p3ink"); import crustcut as C
def write(f,old,n):
    N=np.full((n,n,n,2),2**64-1,"<u8"); o=0; os.makedirs(os.path.dirname(f),exist_ok=True)
    with open(f+".part","wb") as F:
        for c,b in sorted(old.items()): F.write(b); N[c]=(o,len(b)); o+=len(b)
        x=N.tobytes(); F.write(x); F.write(struct.pack("<I",C.crc(x)))
    os.replace(f+".part",f); return o
if sys.argv[1]=="squeeze":
    for name in sys.argv[2:]:
        for lv in ("0","2"):
            d=f"ct/{name}/{lv}"
            if not os.path.exists(d+"/zarr.json"): continue
            m=json.load(open(d+"/zarr.json")); n=m["chunk_grid"]["configuration"]["chunk_shape"][0]//m["codecs"][0]["configuration"]["chunk_shape"][0]; a=b=k=0
            for f in glob.glob(d+"/c/*/*/*"):
                if f.endswith(".part"): continue
                z=os.path.getsize(f); a+=z
                if z<16*n**3+4: os.unlink(f); continue
                with open(f,"rb") as F:
                    F.seek(z-16*n**3-4); I=np.frombuffer(F.read(16*n**3),"<u8").reshape(n,n,n,2); old={}
                    for t in map(tuple,np.argwhere(I[...,0]!=2**64-1)):
                        F.seek(int(I[t][0])); q=F.read(int(I[t][1]))
                        if len(q)==int(I[t][1]) and any(q[:64]) and any(q[-64:]): old[t]=q
                b+=write(f,old,n); k+=len(old)
            print(name,lv,"%.2f GB -> %.2f GB, %d chunks"%(a/1e9,b/1e9,k),flush=True)
else:
    pat=re.compile(os.environ.get("FINE","^$")); only=re.compile(os.environ.get("ONLY",".")); D=collections.defaultdict(list); t0=time.time()
    for l in open("windows.tsv"):
        w,s,scan,um,z,y,x=l.rstrip().split("\t")
        if only.search(f"{s}.{w}"): D[scan].append((f"{s}.{w}",float(um),np.array([z,y,x],float)))
    for scan,W in D.items():
        fine=W[0][1]<4; us=W[0][1]*(4 if fine else 1); h=128*9.6/us+4
        for lv in ((2,0) if fine else (0,)):
            S=C.Scan(scan,lv); K=[]
            for nm,um,c in W:
                if fine and lv==0 and not pat.search(nm): continue
                q=4 if fine and lv==0 else 1; a=np.maximum(np.floor((c-h)*q).astype(int)-32,0)//S.c; b=(np.ceil((c+h)*q).astype(int)+32)//S.c; K.append(np.stack(np.meshgrid(*[np.arange(a[i],b[i]+1) for i in range(3)],indexing="ij"),-1).reshape(-1,3))
            if K: g=C.GOT[0]; S.need(np.concatenate(K)); print(scan.split("/")[-1],lv,len(K),"windows, %.2f GB, %.0f s"%((C.GOT[0]-g)/1e9,time.time()-t0),flush=True)
