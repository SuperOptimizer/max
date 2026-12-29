"""pull.py START.nwc NET.nwc A OUT.nwc: the net's weights pulled back towards its start, START + A (NET - START), every tensor, in a copy of NET (both as light.py writes them)"""
import sys,os,struct,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/../.."); from ckcheck import raw,rd
def at(b):   # name -> (place of its numbers, how many)
    assert bytes(b[:6])==b"NWCKPT","not a checkpoint"; n=struct.unpack("<I",b[12:16])[0]; p=16; T={}
    for _ in range(n):
        k=struct.unpack("<I",b[p:p+4])[0]; name=bytes(b[p+4:p+4+k]).decode(); h=p+4+k; rk=struct.unpack("<I",b[h+4:h+8])[0]; m=int(np.prod(struct.unpack(f"<{rk}q",b[h+8:h+8+8*rk]))); p=h+8+8*rk; T[name]=(p,m); p+=4*m
    return T
s,b,a=bytes(raw(rd(sys.argv[1]))),bytearray(raw(rd(sys.argv[2]))),float(sys.argv[3]); S,T=at(s),at(b); assert {k:v[1] for k,v in S.items()}=={k:v[1] for k,v in T.items()},"not the same net"; d=w=0.
for k,(p,m) in T.items():
    x=np.frombuffer(s,"<f4",m,S[k][0]); y=np.frombuffer(b,"<f4",m,p); z=(x+a*(y-x)).astype("<f4"); d+=float(((z-x).astype("f8")**2).sum()); w+=float((x.astype("f8")**2).sum()); b[p:p+4*m]=z.tobytes()
open(sys.argv[4]+".part","wb").write(b); os.replace(sys.argv[4]+".part",sys.argv[4]); print(f"{sys.argv[4]}: {len(T)} tensors, {(d/w)**.5:.4f} of the weights' length from the start")
