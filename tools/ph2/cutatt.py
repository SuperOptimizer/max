"""cutatt.py CKPT OUT-PREFIX [BLOCKS (8); 0: only OUT-notr, whatever stands at the bottom (its last tensor, the layer that adds it, is nought)]: three copies of a net with its attention cut, to see what it is worth: OUT-uni.nwc, every query and key nought (each cell sees the plain mean of the window: where to look is lost), OUT-noatt.nwc, what
attention adds nought (each cell alone), OUT-notr.nwc, all that the blocks at the bottom add nought. Only the averaged weights, which infer reads. The first tensor of the blocks is 10000 (net24.h, att24)"""
import os,struct,sys,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); from ckcheck import raw,rd; from ph2.avg import at
N=int(sys.argv[3]) if len(sys.argv)>3 else 8; S=raw(rd(sys.argv[1])); T=at(S); sh=lambda k: np.frombuffer(S,np.float32,T[k][1],T[k][0])
last=max(int(k[4:]) for k in T if k.startswith("ema.1") and len(k)==9); assert not N or last==10004+14*N,last; C=T["ema.10006"][1]//3
for kind in ("uni","noatt","notr") if N else ("notr",):
    b=bytearray(S)
    def nought(k,m=None):
        p,c=T[k]; v=np.frombuffer(b,np.float32,c,p).copy(); v[slice(None) if m is None else m]=0; b[p:p+4*c]=v.tobytes()
    if kind=="notr": nought(f"ema.{last}")
    for i in range(N) if kind!="notr" else ():
        o=10004+14*i
        if kind=="uni": nought(f"ema.{o+2}",np.arange(3*C)<2*C); nought(f"ema.{o+10}",np.tile(np.arange(3*C)<2*C,C))
        else: nought(f"ema.{o+5}"); nought(f"ema.{o+11}")
    open(sys.argv[2]+f"-{kind}.nwc","wb").write(b); print(sys.argv[2]+f"-{kind}.nwc")
