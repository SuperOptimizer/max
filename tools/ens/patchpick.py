# patchpick.py: places where a hand's labels and the teachers' maps lie on one sheet together: the points (scan voxels), both values; the chunks of 192 to read
import functools; print=functools.partial(print,flush=True)
import os,sys,ctypes,numpy as np,collections
from scipy import ndimage as nd
Z=ctypes.CDLL("libzstd.so.1"); Z.ZSTD_decompress.restype=ctypes.c_size_t; Z.ZSTD_decompress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
def chunk(d,k):
    f=d+"/%d.%d.%d"%k
    if not os.path.exists(f): return np.zeros((128,)*3,np.uint8)
    b=open(f,"rb").read(); o=np.empty((128,)*3,np.uint8); n=Z.ZSTD_decompress(o.ctypes.data,o.size,b,len(b)); assert n==o.size,(f,n); return o
L="/root/lab/set/"; P="/root/ph2/long/"
def keys(d): return {tuple(map(int,n.split("."))) for n in os.listdir(d) if n[0]!="."}
def M(scan,lab):
    for i in range(8):
        for l in open(P+"big-0%d.lst"%i):
            t=l.split()
            if len(t)==20 and scan in t[4] and t[7].endswith("/"+lab): return np.array(t[8:],float).reshape(3,4),t[4]
def crops(scan,labs,m):   # crops seen, in label voxels
    r=[]
    for i in range(8):
        for l in open(P+"big-0%d.lst"%i):
            t=l.split()
            if scan in t[4]: r.append([*map(float,t[:4])])
    return np.array(r)
for name,h,a,scan,um in (("0814","all-pherc0814-v2.zarr","atlas-pherc0814.zarr","20261223201937",9.362),("1447","pherc1447-nader.zarr","atlas-pherc1447.zarr","20261223155235",8.64)):
    H,A=L+h,L+a; K=sorted(keys(H)&keys(A)); n={}; ink={}
    for k in K:
        x,y=chunk(H,k),chunk(A,k); b=(x>0)&(x!=2)&(y>0)&(y!=2)|((x==2)&(y>0)); n[k]=int(b.sum()); ink[k]=int(((x>127)&b).sum())
    print(name,len(K),"chunks,",sum(v>2000 for v in n.values()),"with over 2,000 voxels known to both; ink by hand",sum(ink.values())/max(1,sum(n.values())))
    m,sp=M(scan,h); C=crops(scan,0,m); done=np.zeros((0,3)); got=0
    # centres: the chunk with the most ink of the hand in its 7^3
    sc={k:sum(min(ink.get((k[0]+i,k[1]+j,k[2]+l),0),4000) for i in range(-3,4) for j in range(-3,4) for l in range(-3,4)) for k in K}
    for k in sorted(K,key=lambda k:-sc[k]):
        if got==3: break
        if len(done) and (np.abs(done-np.array(k)).max(1)<7).any(): continue
        done=np.vstack([done,k]); o=np.array(k)-3; B=np.zeros((896,)*3,np.uint8); D=B.copy()
        for i in range(7):
            for j in range(7):
                for l in range(7):
                    q=(int(o[0]+i),int(o[1]+j),int(o[2]+l)); s=(slice(i*128,i*128+128),slice(j*128,j*128+128),slice(l*128,l*128+128)); B[s]=chunk(H,q); D[s]=chunk(A,q)
        # the sheet: the hand's known voxels, made a little thicker, by connection
        lb,nl=nd.label(nd.binary_dilation(B>0,iterations=2)); b=np.where((B>127)&(D>0),lb,0); c=np.bincount(b.ravel()); c[0]=0; w=int(c.argmax()); q=np.argwhere((lb==w)&(B>0)); hv=B[tuple(q.T)]; tv=D[tuple(q.T)]
        p=q+o*128+.5; s=np.linalg.solve(m[:,:3],(p-m[:,3]).T).T   # scan voxels
        near=((C[:,:3]+C[:,3:]>s.min(0))&(C[:,:3]<s.max(0))).all(1).sum()
        u=np.unique(np.floor(s/192).astype(int),axis=0); f="/root/wit/pic-%s-%d"%(name,got); np.savez_compressed(f+".npz",s=s.astype(np.float32),hand=hv,teach=tv); np.savetxt(f+".lst",u,"%d")
        print(f,"chunk",k,"points",len(q),"known to the teachers too",int((tv>0).sum()),"ink by hand %.2f"%(hv>127).mean(),"chunks of 192:",len(u),"scan z",int(s[:,0].min()),int(s[:,0].max()),"size mm",np.round((s.max(0)-s.min(0))*um/1000,1),"crops of the run near",int(near)); got+=1
    print(sp)
