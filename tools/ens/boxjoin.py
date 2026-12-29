"""boxjoin.py PHERC URL SCAN.zarr UM BAR LABDIR WORK [SKIP]: a scroll's published label volumes (URL: the folder with BOX.tar, BOX.tar.sha256; in each BOX.zarr on the scan's own voxels, 1 + 254 p of the three teachers' mean; or a folder here with NNN-BOX.tar.zst that hold the same) for the long run. Each box once: fetched, its sum
compared, unpacked into LABDIR; refused if it has not the scan's own shape, or if a label lies at or over slice BAR (the reserved end, tools/reserved.py). Then windows as p3join.py's: cubes of 2.4 mm from a place drawn by lot, 1,500 known face voxels or more, whole below BAR
-> WORK/BOX.lst (naming the stretched copy, stretch.sh), WORK/got.tsv. DOWN=4: the labels lie on the scan brought down that many times (PHerc1667: a 2.4 um scan, labels at 9.6), SHAPE, UM and BAR of the scan as it is. SKIP: Z0-Z1, boxes that touch these slices are left for later. Boxes that are not there yet come with the next call; prints BOXDONE, what is held and what there is"""
import glob,hashlib,io,json,os,re,sys,tarfile,time,urllib.request,zlib,numpy as np
from concurrent.futures import ProcessPoolExecutor
from numcodecs import Zstd
SIDE=352; DOWN=int(os.environ.get("DOWN","1"))
def get(u):
    for t in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"curl/8"}),timeout=120).read()
        except Exception as e: err=e; time.sleep(2+4*t)
    raise err
def packed(f,n):   # BOX.tar and its sum out of a NNN-BOX.tar.zst, as the inking machine leaves it in the store (its maps are passed over)
    import subprocess; P=subprocess.Popen(["zstd","-dcq","--long=31",f],stdout=subprocess.PIPE); G={}
    with tarfile.open(fileobj=P.stdout,mode="r|",bufsize=1<<20) as t:
        for m in t:
            k=m.name.split("/")[-1]
            if m.isfile() and k in (n+".tar",n+".tar.sha256"): G[k]=t.extractfile(m).read()
    assert P.wait()==0,f; b=G[n+".tar"]; return b,G.get(n+".tar.sha256") or hashlib.sha256(b).hexdigest().encode()   # (without a sum of its own: the store compared the whole file's when it was fetched)
def one(j):
    n,U,S,UM,BAR,L,W,SH=j; b,h=packed(glob.glob(f"{U}/[0-9]*-{n}.tar.zst")[0],n) if U[0]=="/" else (get(f"{U}/{n}.tar"),get(f"{U}/{n}.tar.sha256")); h=h.decode().split()[0]
    if hashlib.sha256(b).hexdigest()!=h: return n,None,"another sum"
    z=f"{L}/{n}.zarr"; C={}; top=0; F={}
    for m in tarfile.open(fileobj=io.BytesIO(b)):
        if m.isfile() and m.name.lstrip("./").startswith(n+".zarr/"): F[m.name.split(n+".zarr/")[1]]=m
    T=tarfile.open(fileobj=io.BytesIO(b)); a=json.loads(T.extractfile(F[".zarray"]).read())
    if a["shape"]!=SH or a["chunks"]!=[128]*3 or a["dtype"]!="|u1": return n,None,f"not the scan's grid: {a['shape']}, the scan's is {SH}"
    D={}
    for c,m in F.items():
        D[c]=T.extractfile(m).read()
        if c[0]==".": continue
        v=np.frombuffer(Zstd().decode(D[c]),np.uint8).reshape(128,128,128); k=[int(i)*4 for i in c.split(".")]
        if v.any(): top=max(top,int(c.split(".")[0])*128+int(np.flatnonzero(v.any((1,2)))[-1]))
        s=((v>0)&(v!=2)).reshape(4,32,4,32,4,32).sum((1,3,5))
        for i in np.argwhere(s): C[tuple(int(x+y) for x,y in zip(k,i))]=int(s[tuple(i)])
    if top>=BAR: return n,None,f"a label at slice {top}, the bar is {BAR}"
    os.makedirs(z,exist_ok=True)
    for c,x in D.items(): open(f"{z}/{c}.t","wb").write(x); os.replace(f"{z}/{c}.t",f"{z}/{c}")
    r=np.random.default_rng(zlib.crc32(n.encode())); o=r.integers(0,8,3); Q={}; out=[]
    for k,s in C.items(): w=tuple((np.array(k)+o)//8); Q[w]=Q.get(w,0)+s
    for w,s in sorted(Q.items()):
        if s<1500: continue
        q=((np.array(w)*8-o+4)*32-SIDE/2).astype(int)//2*2; q=np.maximum(q,32)
        if any(q[i]+SIDE+32>SH[i] for i in range(3)) or q[0]+SIDE+32>BAR: continue
        a,b=1/DOWN,-(DOWN-1)/2/DOWN; out.append("%d %d %d %d %s/0 - %g %s %g 0 0 %g 0 %g 0 %g 0 0 %g %g\n"%(*(q*DOWN),SIDE*DOWN,S,UM,z.replace("/root/lab/","/root/lab/s/"),a,b,a,b,a,b))
    open(f"{W}/{n}.lst","w").writelines(out); return n,len(out),(sum(C.values()),top)
if __name__=="__main__":
    P,U,S=sys.argv[1:4]; UM=float(sys.argv[4]); BAR=int(sys.argv[5]); L,W=sys.argv[6:8]; K=[int(x) for x in sys.argv[8].split("-")] if len(sys.argv)>8 else None; U=U.rstrip("/")
    for d in (L,W): os.makedirs(d,exist_ok=True)
    G=W+"/got.tsv"; got={l.split("\t")[0] for l in open(G)} if os.path.exists(G) else set(); J=S+"/0/"; SH=json.load(open(J+("zarr.json" if os.path.exists(J+"zarr.json") else ".zarray")))["shape"]; SH=[-(-n//DOWN) for n in SH]; BAR=-(-BAR//DOWN)
    A=sorted(set(re.findall(r'(%s-z\d+-y\d+-x\d+)\.tar\.zst'%P," ".join(os.listdir(U))) if U[0]=="/" else re.findall(r'href="(%s-z\d+-y\d+-x\d+)\.tar\.sha256"'%P,get(U+"/").decode()))); z=lambda n: int(re.search(r"-z(\d+)",n)[1]); B=[n for n in A if n not in got and not (K and z(n)<K[1] and z(n)+1536>K[0])]; bad=0
    with ProcessPoolExecutor(int(os.environ.get("JOBS","6"))) as X:
        for n,w,x in X.map(one,[(n,U,S,UM,BAR,L,W,SH) for n in B]):
            if w is None: print("BOXREFUSED",n,x,flush=True); bad+=1; continue
            open(G,"a").write(f"{n}\t{w}\t{x[0]}\n"); print(time.strftime("%H:%M",time.gmtime()),n,f"{w} windows, {x[0]/1e6:.1f} M face voxels, highest label at slice {x[1]}",flush=True)
    print("BOXDONE",P,len(got)+len(B)-bad,"held of",len(A),"there;",len([n for n in A if n not in got and n not in B]),"left for later;",bad,"refused")
