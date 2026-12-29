"""widen.py LIGHT.nwc OUT.nwc [SEED]: the 2.4 um net 8,48,128,256,320,320/../8,384,1 with every width but the first (8 maps at 4.8 um) doubled, saying what it said before: every channel stands there twice, side by side (so the eight groups of the norms keep their sums),
and what a layer took from a channel is split between the two, u and 1 - u, u drawn for every weight from -.5 to 1.5: the twins get other gradients from the first step on. After a layer whose maps are folded out (nt_pixel_shuffle, 8 channels a map) a map's eight stand twice. The attention keeps its width"""
import sys,os,struct,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/../.."); from ckcheck import raw,rd,tensors
b=raw(rd(sys.argv[1])); T=tensors(b); r=np.random.default_rng(int(sys.argv[3]) if len(sys.argv)>3 else 1); n=struct.unpack("<I",b[12:16])[0]; p=16
FOLD={120,136,152,168}; O=[]
def twin(v,fold):   # along axis 0
    return np.repeat(v,2,0) if not fold else np.repeat(v.reshape(-1,8,*v.shape[1:]),2,0).reshape(-1,*v.shape[1:])
def split(v):   # along axis 1: a channel's weights to its two copies
    u=r.uniform(-.5,1.5,v.shape).astype(np.float32); w=np.empty((v.shape[0],2*v.shape[1],*v.shape[2:]),np.float32); w[:,::2]=v*u; w[:,1::2]=v-w[:,::2]; return w
for k,v in T.items():
    i=int(k.split(".")[1]); f=i-1 in FOLD or i in FOLD
    out=inn=False
    if 4<=i<177 or 20000<=i: out=not(i==176 or (i>=20000 and i%4>1)); inn=v.ndim==5 and i!=4
    if 10000<=i<20000: out=i in (10000,10001,10116); inn=i==10002
    w=v
    if inn: w=split(w)
    if out: w=twin(w,f)
    O.append((k,np.ascontiguousarray(w,np.float32)))
X=[]
for _ in range(n):   # (a tensor's head: name, four bytes of its kind, rank, sides; and what stands after the tensors)
    k=struct.unpack("<I",b[p:p+4])[0]; h=p+4+k; X.append(b[h:h+4]); rk=struct.unpack("<I",b[h+4:h+8])[0]; p=h+8+8*rk+4*int(np.prod(struct.unpack(f"<{rk}q",b[h+8:h+8+8*rk])))
w=open(sys.argv[2]+".part","wb"); w.write(b[:16])
for (k,v),x in zip(O,X): w.write(struct.pack("<I",len(k))+k.encode()+x+struct.pack("<I",v.ndim)+struct.pack(f"<{v.ndim}q",*v.shape)+v.tobytes())
w.write(b[p:]); w.close(); os.replace(sys.argv[2]+".part",sys.argv[2]); print(sys.argv[2],n,"tensors, %.1f M values, before %.1f"%(sum(v.size for _,v in O)/1e6,sum(v.size for v in T.values())/1e6),len(b)-p,"bytes after them")
