"""takemap.py FOLDER O: an unwrap in today's form (map/unroll.map.*) as src/mend.c reads it: O.xyz.f4, O.g.u8, O.txt, O.centre.txt, and its layers rim, imp, hold, air as O.LAYER.u8"""
import sys,json,glob,io,numpy as np,zstandard
from concurrent.futures import ThreadPoolExecutor
D,O=sys.argv[1:3]; P=sorted(glob.glob(D+"/map/unroll.map.[0-9]*")) or [D+"/map/unroll.map"]
class Cat:
    def __init__(s,P): s.f=[open(p,"rb") for p in P]; s.i=0
    def read(s,n):
        o=b""
        while len(o)<n and s.i<len(s.f):
            b=s.f[s.i].read(n-len(o)); o+=b
            if len(o)<n and not b: s.i+=1
        return o
    def readline(s): return s.f[0].readline()
f=Cat(P); J=json.loads(f.readline()); h,w,B=J["h"],J["w"],J["block"]; un=lambda b: np.frombuffer(zstandard.ZstdDecompressor().decompress(b,max_output_size=1<<31),"u1"); M=np.memmap(O+".xyz.f4","f4","w+",shape=(h,w,3))
def one(a):
    i,b=a; q=un(b).reshape(4,-1).T.copy().view("<i4").reshape(h,-1,3); q=np.cumsum(np.cumsum(q,0,dtype="i4"),1,dtype="i4"); M[:,i*B:i*B+q.shape[1]]=np.where((q!=0).any(2,keepdims=True),q/J["scale"],np.nan).astype("f4")
with ThreadPoolExecutor(4) as e:
    for k in range(0,len(J["xyz"]),4): list(e.map(one,[(i,f.read(J["xyz"][i])) for i in range(k,min(k+4,len(J["xyz"])))]))
M.flush()
for e,n in J["maps"].items():
    b=f.read(n)
    if e in("g","ct","rim","imp","hold","air","sure"): a=un(b); print(e,a.size==h*w,(a>0).mean().round(4)); a.tofile(O+"."+e+".u8")
open(O+".txt","w").write("%d %d 0 0 4.0\n"%(h,w)); open(O+".centre.txt","wb").write(open(D+"/centre-line-z-y-x.txt","rb").read()); print(h,w,"nodes",np.isfinite(M[::7,::7,0]).mean().round(3),"scale",J["scale"],"block",B)
