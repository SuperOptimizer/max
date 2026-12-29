# list.py WIN.tsv SHAPES.json LABDIR OUT.lst [N 2400] [SEED]: windows.py's windows as the trainer's list, labels on the scan's own voxels (a 2.4 um scan: its level 2): z y x side scan - um labels matrix. A window with under 1,500 known face voxels is left out; prints them by set and the labelled cm2 a window. OUT.items and OUT.at/: the same windows for train.c, the 9.6 um net (centres, @FILE)
import sys,os,re,json,collections,numpy as np
from numcodecs import Zstd
from multiprocessing import Pool
W,SH,L,O=sys.argv[1:5]; N=int((sys.argv+["2400"])[5]); SD=int((sys.argv[6:]+["20261226"])[0]); SH=json.load(open(SH)); SIDE=lambda um: int(int(np.ceil(1024*2.4/um*np.exp(.06)+8+15))//16*16)+64
def box(z,o,d):
    v=np.zeros((d,)*3,np.uint8); o=np.array(o)
    for c in np.ndindex(*((o+d-1)//128-o//128+1)):
        k=np.array(c)+o//128; f=f"{z}/{k[0]}.{k[1]}.{k[2]}"
        if not os.path.exists(f): continue
        b=np.frombuffer(Zstd().decode(open(f,"rb").read()),np.uint8).reshape(128,128,128); a=np.maximum(k*128,o); e=np.minimum(k*128+128,o+d); v[tuple(slice(a[i]-o[i],e[i]-o[i]) for i in range(3))]=b[tuple(slice(a[i]-k[i]*128,e[i]-k[i]*128) for i in range(3))]
    return v
def one(l):
    f=l.rstrip("\n").split("\t"); A=np.array(f[7:19],float).reshape(3,4); um=float(f[2]); d=SIDE(um); c=A[:,:3]@np.array(f[3:6],float)+A[:,3]; top=np.array(SH[f[1]]); o=np.floor((c-d/2)/2+.5).astype(int)*2; o=np.minimum(np.maximum(o,0),(top-d)//2*2); i=re.search(r"/(20\d{12})-",f[1])[1]; fine=um<4; z=f"{L}/{f[0]}.{i}.zarr"; q=4 if fine else 1; h=int(1024*2.4/um/q)
    m=((o+d/2)/q-h/2).astype(int); v=box(z,np.maximum(m,0),h); k=(v>0)&(v!=2); t=(v[k].astype(float)-1)/254; M="0.25 0 0 -0.375 0 0.25 0 -0.375 0 0 0.25 -0.375" if fine else "1 0 0 0 0 1 0 0 0 0 1 0"
    return f[0],um,int(k.sum()),k.sum()*(um*q*1e-4)**2/4,float(t.sum()),float((t>.5).sum()),float((t>.99).sum()),f"{o[0]} {o[1]} {o[2]} {d} /root/scans/{f[1].split('/')[-1]}/0 - {um:g} {z} {M}",(f"{f[0]}.{i}",f"/root/scans/{f[1].split('/')[-1]}/{2 if fine else 0}",um*q,z,((o+d/2)/q).round().astype(int).tolist())
if __name__=="__main__":
    with Pool(12) as e: R=e.map(one,open(W).read().split("\n")[:-1],chunksize=8)
    G=[r for r in R if r[2]>=1500]; D=collections.defaultdict(list)
    for r in G: D[r[0]].append(r)
    p=np.random.default_rng(SD).permutation(len(G))[:N]; open(O,"w").write("\n".join(G[i][7] for i in p)+"\n"); I=collections.defaultdict(list); os.makedirs(O+".at",exist_ok=True)
    for i in p: I[G[i][8][:4]].append(G[i][8][4])
    with open(O+".items","w") as e:
        for (n,ct,u,z),c in sorted(I.items()): open(f"{O}.at/{n}","w").write("".join("%d %d %d\n"%tuple(x) for x in c)); e.write(f"{n}\t{ct}\t-\t@{os.path.abspath(O)}.at/{n}\t-\t{len(c)}\t{u:g}\tens\t{z}\n")
    for s,x in sorted(D.items()): a=np.array([[y[3],y[4]/max(y[2],1),y[5]/max(y[2],1),y[6]/max(y[2],1)] for y in x]); print("%-18s %3d windows (%d coarse), %.2f cm2 a window, mean target %.3f, over .5 %.3f, at 1 %.3f"%(s,len(x),sum(y[1]>4 for y in x),a[:,0].mean(),*np.average(a[:,1:],axis=0,weights=a[:,0]+1e-9)))
    print(len(R)-len(G),"windows without a face left out;",min(N,len(G)),"in the list; %.0f cm2 in all, %d of %d from coarse scans"%(sum(G[i][3] for i in p),sum(G[i][1]>4 for i in p),len(p)))
