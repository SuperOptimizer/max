"""onevol.py OLD.tsv DENSE OUT: today's strip labels of a scroll, which lie as many boxes (BOX.zarr, each on the scan's whole grid, only its own chunks there), as one volume on that grid: for the control arm, whose windows are cubes of 1024^3 that no single box holds
OLD.tsv, a line a scroll: NAME, FOLDER of the boxes. OUT/X.zarr/0 takes the name X that DENSE/NAME.ok gives the dense volume (dense7.py), so that a list for the one arm becomes the other's by the folder's name alone. A scroll without its .ok is left out
A chunk that one box holds is a hard link. One that several hold (seven in ten: the sheets of neighbouring boxes pass through it) is joined voxel by voxel: a read face (all but 0 and 2) before blank by place (2), that before unknown; where two boxes read a face there, the box with more read voxels in the chunk. (Until 28 December, 21:50 UTC only that box's chunk was kept: .21 of the labels in such chunks were lost.) JOBS (16)"""
import sys,os,json,glob,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
from numcodecs import Zstd
def one(j):
    t,F=j; A=[]
    for f in F: a=np.frombuffer(Zstd().decode(open(f,"rb").read()),"u1"); A.append((int(((a>0)&(a!=2)).sum()),f,a))
    A.sort(key=lambda x: (-x[0],x[1])); o=np.zeros_like(A[0][2])
    for _,_,a in A: m=((o==0)|(o==2))&(a>0)&(a!=2); o[m]=a[m]; m=(o==0)&(a==2); o[m]=2
    open(t+".t","wb").write(Zstd(level=3).encode(o.tobytes())); os.replace(t+".t",t); return A[0][0],int(((o>0)&(o!=2)).sum())
def main(tsv,D,O):
    for l in open(tsv):
        if not l.strip() or l[0]=="#": continue
        n,d=l.split()[:2]
        if not os.path.exists(f"{D}/{n}.ok"): print(n,"not asked for"); continue
        o=f"{O}/{open(f'{D}/{n}.ok').read().split()[0]}/0"; os.makedirs(o,exist_ok=True); B=sorted(glob.glob(d+"/*.zarr")); m=None; N=collections.defaultdict(list)
        for b in B:
            q=json.load(open(b+"/.zarray")); a=(q["shape"],q["chunks"],q.get("dimension_separator","."),q["compressor"]["id"] if q["compressor"] else None,q["fill_value"])
            if m is None: m=a; open(o+"/.zarray","w").write(json.dumps(q))
            assert a==m and a[2]=="." and a[1]==[128]*3 and a[3]=="zstd",(b,a,m)
            for f in os.scandir(b):
                if f.name[0].isdigit(): N[f.name].append(f.path)
        for k,F in N.items():
            t=o+"/"+k
            if len(F)==1 and not (os.path.exists(t) and os.path.samefile(F[0],t)): os.path.exists(t) and os.remove(t); os.link(F[0],t)
        J=[(o+"/"+k,F) for k,F in N.items() if len(F)>1]
        with ProcessPoolExecutor(int(os.environ.get("JOBS","16"))) as e: R=np.array(list(e.map(one,J,chunksize=64)) or [(0,0)])
        assert len(N)>100,(n,"too few chunks",len(N)); print(f"{n}: {len(B)} boxes, {len(N)} chunks in one volume, {len(J)} held by more than one, their read voxels {R[:,1].sum()} where the fullest box alone has {R[:,0].sum()}",flush=True)
    print("ONEVOLDONE")
if __name__=="__main__": main(*sys.argv[1:4])
