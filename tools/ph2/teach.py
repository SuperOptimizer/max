"""teach.py: another net's answers as soft targets on coarse scans (over 3.5 um), for first24's lists.
teach.py at LIST DIR SCAN,SCAN..: the windows of LIST read from scans whose path holds one of these: DIR/scans.tsv (path, um, name) and DIR/NAME.at (each window's first cell), for infer --at DIR/NAME.at --raw RAW/NAME
teach.py map DIR RAW OUT: OUT/NAME.zarr/0, on the scan's own voxels (zarr v2, u8, zstd, chunks of 128): 0 where no window says anything, else 1 + 254 p, the plain mean of the windows over a voxel, linear between their cells of 9.6 um; a window's outer 8 cells are left out
teach.py list LIST OUT NEW: LIST with these maps in the place of its "-" where OUT has one. first24 asks a map only where no label knows"""
import sys,os,json,ctypes,numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H+"/..",H+"/../ph1"]
def nm(ct): p=ct.rstrip("/").removesuffix("/0").split("/"); return p[-1] if p[-1]!="ct.zarr" else p[-2]
C=128; RIM=8; P=256
def zc(b):
    try: import zstandard; return zstandard.ZstdCompressor(3).compress(b)
    except ImportError: pass
    Z=zc.Z=getattr(zc,"Z",None) or ctypes.CDLL("libzstd.so.1"); Z.ZSTD_compressBound.restype=Z.ZSTD_compress.restype=ctypes.c_size_t; Z.ZSTD_compressBound.argtypes=[ctypes.c_size_t]; Z.ZSTD_compress.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_char_p,ctypes.c_size_t,ctypes.c_int]
    n=Z.ZSTD_compressBound(len(b)); u=ctypes.create_string_buffer(n); m=Z.ZSTD_compress(u,n,b,len(b),3); return u.raw[:m]   # (in this order: raw copies what is there)
def lin(v,q,a):   # v along axis a at places q
    i=np.floor(q).astype(int); f=(q-i).astype(np.float32); s=[1,1,1]; s[a]=len(q); f=f.reshape(s); return np.take(v,i,a)*(1-f)+np.take(v,i+1,a)*f
def chunk(j):   # the mean of the windows (file, first cell) over chunk c of a scan of um
    f,c,W,um=j; S=9.6/um; s=np.zeros((C,)*3,np.float32); n=np.zeros((C,)*3,np.float32)
    for w,o in W:
        q=[(np.arange(C)+c[a]*C-o[a])/S for a in range(3)]; k=[np.nonzero((x>=RIM)&(x<=P-1-RIM))[0] for x in q]
        if min(map(len,k))==0: continue
        q=[x[i] for x,i in zip(q,k)]; lo=[int(x[0]) for x in q]; hi=[min(int(x[-1])+2,P) for x in q]; r=np.asarray(np.memmap(w,np.uint8,"r",shape=(P,)*3)[tuple(slice(a,b) for a,b in zip(lo,hi))]); r=np.pad(r,[(0,1)]*3,mode="edge")
        m=(r>0).astype(np.float32); p=m/(1+np.exp(-(r.astype(np.float32)-128)/16))
        for a in range(3): p=lin(p,q[a]-lo[a],a); m=lin(m,q[a]-lo[a],a)
        i=np.ix_(*k); ok=m>.5; s[i]+=np.where(ok,p/np.maximum(m,.5),0); n[i]+=ok
    if not n.any(): return 0
    os.makedirs(os.path.dirname(f),exist_ok=True); open(f+".t","wb").write(zc(np.where(n>0,np.rint(1+254*s/np.maximum(n,1)),0).astype(np.uint8).tobytes())); os.replace(f+".t",f); return 1
def main(a):
    if a[0]=="at":
        from unseen import place
        os.makedirs(a[2],exist_ok=True); S={}
        for l in open(a[1]):
            if not any(x in l.split()[4] for x in a[3].split(",")): continue
            ct,_,at,_,c,_=place(l,0); S.setdefault((ct,float(l.split()[6])),[]).append(at+c[0])
        with open(a[2]+"/scans.tsv","w") as f:
            for (ct,um),v in S.items(): open(f"{a[2]}/{nm(ct)}.at","w").write("".join("%.4f %.4f %.4f\n"%tuple(x) for x in v)); f.write(f"{ct}\t{um}\t{nm(ct)}\n"); print(nm(ct),len(v),"windows")
    elif a[0]=="map":
        from multiprocessing import Pool
        for l in open(a[1]+"/scans.tsv"):
            ct,um,n=l.rstrip("\n").split("\t"); um=float(um); z=ct+"/zarr.json"; sh=json.load(open(z if os.path.exists(z) else ct+"/.zarray"))["shape"]; T={}
            for r in open(f"{a[2]}/{n}/windows.tsv"):
                r=r.split("\t"); o=np.array(r[3:6],float); lo=np.maximum(np.ceil(o+RIM*9.6/um),0).astype(int)//C; hi=np.minimum(np.floor(o+(P-1-RIM)*9.6/um),np.array(sh)-1).astype(int)//C
                for k in np.ndindex(*(hi-lo+1)): T.setdefault(tuple(int(v) for v in lo+k),[]).append((f"{a[2]}/{n}/{r[0]}.{r[1]}.{r[2]}.u8",o))
            d=f"{a[3]}/{n}.zarr/0" if not n.endswith(".zarr") else f"{a[3]}/{n}/0"; os.makedirs(d,exist_ok=True); json.dump(dict(zarr_format=2,shape=sh,chunks=[C]*3,dtype="|u1",compressor=dict(id="zstd",level=3),fill_value=0,order="C",filters=None,dimension_separator="/"),open(d+"/.zarray","w"))
            with Pool(int(os.environ.get("JOBS","14"))) as E: g=sum(E.imap_unordered(chunk,[("%s/%d/%d/%d"%(d,*c),c,W,um) for c,W in sorted(T.items())],8))
            print("TAUGHT",n,g,"of",len(T),"chunks",flush=True)
    else:
        k=0; o=open(a[3],"w",newline="\n")
        for l in open(a[1]):
            t=l.split(); n=nm(t[4]); d=f"{a[2]}/{n if n.endswith('.zarr') else n+'.zarr'}/0"
            if t[5]=="-" and os.path.exists(d+"/.zarray"): t[5]=d; k+=1
            o.write(" ".join(t)+"\n")
        print(k,"windows have the other net's map beside their labels")
if __name__=="__main__": main(sys.argv[1:])
