"""p358join.py IN WORK LABDIR SCAN.zarr UM BAR: PHerc0358's label volumes as spot.py give brings them (IN/NNN-BOX.tar.zst, checked by hash there; in each BOX.tar with BOX.zarr on the scan's own voxels): unpacked into LABDIR, refused if .zattrs names another scan (without one: if the volume has not the scan's own shape, 15,013 slices against the old scan's 14,744) or a label lies at or over slice BAR (the reserved end),
then windows as p3join.py's: cubes of 2.4 mm from a place drawn by lot, 1,500 known face voxels or more, whole below BAR -> WORK/BOX.lst (naming the stretched copy, stretch.sh), WORK/got.tsv. Private: nothing of it goes anywhere"""
import glob,json,os,re,subprocess,sys,time,zlib,numpy as np
from numcodecs import Zstd
I,W,L,S=sys.argv[1:5]; UM=float(sys.argv[5]); BAR=int(sys.argv[6]); SIDE=352; os.makedirs(W,exist_ok=True); os.makedirs(L,exist_ok=True); G=W+"/got.tsv"; got={l.split("\t")[0] for l in open(G)} if os.path.exists(G) else set(); J=S+"/0/"; SH=json.load(open(J+("zarr.json" if os.path.exists(J+"zarr.json") else ".zarray")))["shape"]; scan=re.search(r"\d{14}",S)[0]
for p in sorted(glob.glob(I+"/*.tar.zst")):
    n=os.path.basename(p)[4:-8]
    if n in got: continue
    q=subprocess.run(f"tar --zstd -xOf {p} ./{n}.tar | tar xf - -C {L} --no-same-owner",shell=True,capture_output=True,text=True)
    z=f"{L}/{n}.zarr"
    if not os.path.isdir(z): print(n,"holds no labels",q.stderr[-120:]); open(G,"a").write(f"{n}\t0\t0\n"); continue
    a=json.load(open(z+"/.zattrs")) if os.path.exists(z+"/.zattrs") else {}; assert (scan in json.dumps(a) if a else json.load(open(z+"/.zarray"))["shape"]==SH),f"{n}: another scan: {a}"; C={}; top=0
    for c in os.listdir(z):
        if c[0]==".": continue
        v=np.frombuffer(Zstd().decode(open(f"{z}/{c}","rb").read()),np.uint8).reshape(128,128,128); k=[int(i)*4 for i in c.split(".")]
        if v.any(): top=max(top,int(c.split(".")[0])*128+int(np.flatnonzero(v.any((1,2)))[-1]))
        s=((v>0)&(v!=2)).reshape(4,32,4,32,4,32).sum((1,3,5))
        for i in np.argwhere(s): C[tuple(int(x+y) for x,y in zip(k,i))]=int(s[tuple(i)])
    if top>=BAR: subprocess.run(["rm","-rf",z]); print("P358REFUSED",n,"a label at slice",top); continue
    r=np.random.default_rng(zlib.crc32(n.encode())); o=r.integers(0,8,3); T={}; out=[]
    for k,s in C.items(): w=tuple((np.array(k)+o)//8); T[w]=T.get(w,0)+s
    for w,s in sorted(T.items()):
        if s<1500: continue
        b=((np.array(w)*8-o+4)*32-SIDE/2).astype(int)//2*2; b=np.maximum(b,32)
        if any(b[i]+SIDE+32>SH[i] for i in range(3)) or b[0]+SIDE+32>BAR: continue
        out.append("%d %d %d %d %s/0 - %g %s 1 0 0 0 0 1 0 0 0 0 1 0\n"%(*b,SIDE,S,UM,z.replace("/root/lab/","/root/lab/s/")))
    open(f"{W}/{n}.lst","w").writelines(out); open(G,"a").write(f"{n}\t{len(out)}\t{sum(C.values())}\n"); print(time.strftime("%H:%M",time.gmtime()),n,f"{len(out)} windows, {sum(C.values())/1e6:.1f} M face voxels, highest label at slice {top}",flush=True)
print("P358DONE",len(open(G).readlines()) if os.path.exists(G) else 0)
