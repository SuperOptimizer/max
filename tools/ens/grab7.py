"""grab7.py BOXES.tsv OUT BOX: boxes of a dense volume and of its scan, brought here for blank7.sh before the run has a list. BOXES.tsv, a line a box: NAME z y x d (the scan's voxels, first and side), the scan's array and the label's as they lie here (/root/scans/S.zarr/0, /root/lab/dense/X.zarr/0), um. REMOTE as for feed.py. BOX: the program out/box
Leaves OUT/dense/NAME.zarr (zarr v2 on the scan's whole grid, only the box's chunks there and nothing outside the box known), OUT/boxes.tsv for test7.sh, OUT/fi.tsv for falseink.py, OUT/blocks-NAME.lst for infer"""
import sys,os,json,subprocess,collections,numpy as np
from concurrent.futures import ThreadPoolExecutor
from numcodecs import Zstd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import feed
def main(tsv,O,BOX):
    U=dict(l.split() for l in open(os.environ["REMOTE"]) if l.strip()); L=[l.split() for l in open(tsv) if l.strip() and l[0]!="#"]; A={}; Z=Zstd(level=3); T=open(O+"/boxes.tsv","w"); F=open(O+"/fi.tsv","w"); ex=ThreadPoolExecutor(32)
    for n,z,y,x,d,ct,la,um in L:
        o=np.array([int(z),int(y),int(x)]); d=int(d); W=[]
        for a,m in ((ct,96),(la,32)):   # (infer's window of 2.46 mm goes 46 voxels past a block of 192; nwc's first read of an array asks for up to 31 voxels past a box, deblocking or not)
            if a not in U: assert os.path.exists(a+"/zarr.json"),"neither here nor in REMOTE: "+a; continue
            a=A.setdefault(a,feed.Arr(a,U[a])); lo=np.maximum(o-m,0)//128; hi=np.minimum(o+d+m,a.shape)-1; G=collections.defaultdict(list)
            for q in np.ndindex(*(hi//128-lo+1)): q=tuple(int(v) for v in np.array(q)+lo); G[tuple(v*128//a.S for v in q)].append(q)
            W+=[ex.submit(a.fetch,q) for q in G.values()]
        [w.result() for w in W]; f=f"{O}/{n}.raw"; subprocess.run([BOX,la,*map(str,o),str(d),str(d),str(d),f],check=True); v=np.fromfile(f,"u1").reshape(d,d,d); os.remove(f)
        S=json.load(open(la+"/zarr.json"))["shape"]; D=f"{O}/dense/{n}.zarr"; os.makedirs(D,exist_ok=True); json.dump({"zarr_format":2,"shape":S,"chunks":[128]*3,"dtype":"|u1","compressor":{"id":"zstd","level":3},"fill_value":0,"order":"C","filters":None},open(D+"/.zarray","w"))
        for q in np.ndindex(*((o+d-1)//128-o//128+1)):
            q=np.array(q)+o//128; c=np.zeros((128,)*3,"u1"); s=np.maximum(q*128,o); e=np.minimum(q*128+128,o+d); c[tuple(slice(i,j) for i,j in zip(s-q*128,e-q*128))]=v[tuple(slice(i,j) for i,j in zip(s-o,e-o))]
            if c.any(): open(D+"/"+".".join(map(str,q)),"wb").write(Z.encode(c.copy(order="C")))
        b0=-(-o//192); b1=(o+d)//192; open(f"{O}/blocks-{n}.lst","w").writelines("%d %d %d\n"%tuple(np.array(k)+b0) for k in np.ndindex(*(b1-b0)))
        T.write(f"{D} {ct} {um} {o[0]} {o[1]} {o[2]} {d}\n"); F.write(f"{D} {um} {o[0]} {o[1]} {o[2]} {d} {ct.split('/')[-2]}\n"); p=(v==1).sum()+(v>2).sum(); print("%s: known %.0f %%, papyrus %.0f %% of it, ink over half %.2f %% of the papyrus; %s blocks to read"%(n,100*(v>0).mean(),100*p/max((v>0).sum(),1),100*(v>132).sum()/max(p,1),np.prod(b1-b0)))
main(*sys.argv[1:4])
