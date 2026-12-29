"""carry.py 137|1.129 WINDOWS.txt OUT.zarr: the ink map of Paris 4 (its own grid: 4.8 um on the 78 keV scan) on another scan's grid of half its voxels (137 keV: level 0; 1.129 um: level 1), where the windows lie (z y x side, in the voxels the net reads). Only the map is resampled, linearly, never the scan.
The place: the team's transform and the smooth field of the shift left (field.py), worked out at 27 points of each chunk of 128^3 and linear between them (largest departure printed). OUT.zarr/0: zarr v2, u8, zstd; a chunk that is missing holds no ink"""
import os,sys,json,time,ctypes,numpy as np; sys.path.insert(0,"/root/two"); src=open("/root/two/render3.py").read(); g={}; exec(src.split("r0,r1,c0,c1=")[0],g); vb,MAP=g["vb"],g["MAP"]; from field import Field; from two import S; from concurrent.futures import ThreadPoolExecutor
Z=ctypes.CDLL("libzstd.so.1"); Z.ZSTD_compress.restype=Z.ZSTD_compressBound.restype=ctypes.c_size_t; Z.ZSTD_compressBound.argtypes=[ctypes.c_size_t]; Z.ZSTD_compress.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_char_p,ctypes.c_size_t,ctypes.c_int]
def zc(b): n=Z.ZSTD_compressBound(len(b)); u=ctypes.create_string_buffer(n); m=Z.ZSTD_compress(u,n,b,len(b),3); return u.raw[:m]
k,win,out=sys.argv[1:4]; F=Field(f"/root/two/w/{'f137' if k=='137' else 'f1'}.npz"); lv=0 if k=="137" else 1; M=vb.Vol(MAP,0)
if os.environ.get("MAPDIR"):   # whole shards on this disk
    import subprocess,threading; MD=os.environ["MAPDIR"]
    class _L:
        def box(s,o,d):
            f=f"/dev/shm/c{os.getpid()}-{threading.get_ident()}.raw"; o=np.array(o,int); d=np.array(d,int); a=np.maximum(o,0); r=subprocess.run(["/root/max/out/box",MD,*map(str,a),*map(str,o+d-a),f],capture_output=True,text=True)
            if r.returncode: raise SystemExit(r.stderr)
            b=np.zeros(d,np.uint8); b[tuple(slice(x,None) for x in a-o)]=np.fromfile(f,np.uint8).reshape(o+d-a); os.unlink(f); return b
    M=_L()
C=128; W=np.loadtxt(win,int,ndmin=2); sh=[-(-(-(-s//2**lv))//2) for s in S[k][2]]
K=set()
for o in W: lo=np.maximum(o[:3]//2,0)//C; hi=np.minimum((o[:3]+o[3])//2,np.array(sh)-1)//C; K|={tuple(int(v) for v in lo+np.array(i)) for i in np.ndindex(*(hi-lo+1))}
K=sorted(K); NP,RK=int(os.environ.get("NP","1")),int(os.environ.get("RK","0")); K=K[RK::NP]; d=out+"/0"; os.makedirs(d,exist_ok=True); json.dump(dict(zarr_format=2,shape=sh,chunks=[C]*3,dtype="|u1",compressor=dict(id="zstd",level=3),fill_value=0,order="C",filters=None,dimension_separator="/"),open(d+"/.zarray","w"))
t=np.linspace(-.5,C-.5,3); g3=np.stack(np.meshgrid(t,t,t,indexing="ij"),-1); ax=(np.arange(C)+.5)/C*2; i0=np.minimum(ax.astype(int),1); fr=(ax-i0).astype(np.float32); bend=[0.]
def lin(v):   # [3,3,3,3] to [C,C,C,3]
    for a in range(3): s=[1]*4; s[a]=C; w=fr.reshape(s); v=np.take(v,i0,a)*(1-w)+np.take(v,i0+1,a)*w
    return v
def way(c): return (F.back(((c*2+.5)+.5)*2**lv-.5)+.5)/2-.5   # a cell of the half grid is two voxels; the level's voxel; the 78 keV scan's place; the map's cell
def one(q):
    f=f"{d}/{q[0]}/{q[1]}/{q[2]}"
    if os.path.exists(f): return 0
    c=np.array(q)*C; p=lin(way((g3+c).reshape(-1,3)).reshape(3,3,3,3).astype(np.float64)); lo=np.floor(p.reshape(-1,3).min(0)).astype(int); n=np.ceil(p.reshape(-1,3).max(0)).astype(int)+2-lo; b=M.box(lo,n)
    if q==K[len(K)//2]: r=np.random.default_rng(0).integers(0,C,(200,3)); bend[0]=np.abs(p[tuple(r.T)]-way(r+c)).max()
    if not b.any(): return 0
    b=b.astype(np.float32); p-=lo; i=np.floor(p).astype(np.int32); w=(p-i).astype(np.float32); o=0; N=n[1]*n[2]; j=i[...,0]*N+i[...,1]*n[2]+i[...,2]; b=b.ravel()
    for e in np.ndindex(2,2,2): o=o+b[j+e[0]*N+e[1]*n[2]+e[2]]*(w[...,0] if e[0] else 1-w[...,0])*(w[...,1] if e[1] else 1-w[...,1])*(w[...,2] if e[2] else 1-w[...,2])
    o=(o+.5).astype(np.uint8)
    if not o.any(): return 0
    os.makedirs(os.path.dirname(f),exist_ok=True); open(f+".t","wb").write(zc(o.tobytes())); os.replace(f+".t",f); return 1
t0=time.time()
with ThreadPoolExecutor(int(os.environ.get("JOBS","20"))) as E: n=sum(E.map(one,K))
print(f"CARRIED {k}: {len(W)} windows, {n} of {len(K)} chunks hold ink; linear between 27 points: off by {bend[0]:.3f} of the map's cells at the most; {vb.GOT[0]/1e6:.0f} MB, {time.time()-t0:.0f} s")
