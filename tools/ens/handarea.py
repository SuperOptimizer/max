# handarea.py VOLUME.zarr UM ..: cm2 of drawn ink and blank in hand label volumes (zarr v2, zstd, 128^3): cells of the painted face counted by columns of 8x8 .. no: by voxels over the paint's thickness, which is measured per chunk as the mean run length along the axis on which the runs are shortest
import sys,os,json,numpy as np
from concurrent.futures import ProcessPoolExecutor as E
try: import zstandard; D=lambda b: zstandard.ZstdDecompressor().decompress(b,max_output_size=1<<21)
except ImportError:
    import ctypes; z=ctypes.CDLL("libzstd.so.1"); z.ZSTD_decompress.restype=ctypes.c_size_t
    def D(b): o=ctypes.create_string_buffer(1<<21); n=z.ZSTD_decompress(o,ctypes.c_size_t(1<<21),b,ctypes.c_size_t(len(b))); return o.raw[:n]
def one(f):
    a=np.frombuffer(D(open(f,"rb").read()),"u1").reshape(128,128,128); H=np.bincount(a.ravel(),minlength=256); out=[H]
    # area: faces of the mask {ink} seen along each axis (runs); area of a sheet with unit normal n is runs_k / |n_k|, and sum runs_k^2 ~ area^2
    for m in (a==255,a==1): out.append(float(np.sqrt(sum(float((np.diff(m.astype("i1"),axis=k,prepend=0)==1).sum())**2 for k in range(3)))))
    return out
if __name__=="__main__":
    for v,um in zip(sys.argv[1::2],sys.argv[2::2]):
        F=[v+"/"+f for f in os.listdir(v) if f[0]!="."]; H=np.zeros(256,"i8"); A=np.zeros(2)
        with E(8) as e:
            for h,i,b in e.map(one,F,chunksize=16): H+=h; A+=(i,b)
        c=(float(um)*1e-4)**2; t=np.argsort(-H[1:])[:4]+1; print(os.path.basename(v),len(F),"chunks; ink %.1f cm2, blank on faces %.1f cm2; ink voxels %.3g"%(A[0]*c,A[1]*c,H[255]),"codes",[(int(k),int(H[k])) for k in t],flush=True)
