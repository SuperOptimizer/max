"""avg.py OUT.nwc A.nwc B.nwc ..: the plain mean of the saves' averaged weights ("ema.." tensors) of ONE run, in a copy of the last save (its other tensors as they are). Never over two seeds or two starts. infer and first24 score read the "ema" tensors"""
import os,struct,sys,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); from ckcheck import raw,rd
def at(b):
    assert bytes(b[:6])==b"NWCKPT","not a checkpoint"; n=struct.unpack("<I",b[12:16])[0]; p=16; T={}
    for _ in range(n):
        k=struct.unpack("<I",b[p:p+4])[0]; name=bytes(b[p+4:p+4+k]).decode(); p+=4+k; rk=struct.unpack("<I",b[p+4:p+8])[0]; sh=struct.unpack(f"<{rk}q",b[p+8:p+8+8*rk]); p+=8+8*rk; c=int(np.prod(sh)); T[name]=(p,c); p+=4*c
    return T
if __name__=="__main__":
    F=sys.argv[2:]; assert len(F)>1; S={}
    for f in F:
        b=bytearray(raw(rd(f))); T=at(b); E={k:np.frombuffer(b,np.float32,c,p) for k,(p,c) in T.items() if k.startswith("ema")}; assert E and (not S or {k:v.size for k,v in S.items()}=={k:v.size for k,v in E.items()}),"other tensors in "+f
        d=np.sqrt(sum(float(((v-S[k]/n)**2).sum()) for k,v in E.items())/sum(float((v.astype("f8")**2).sum()) for v in E.values())) if S else 0; n=F.index(f)+1; print(f,len(E),"tensors, off the mean so far by %.3f of their length"%d)
        for k,v in E.items(): S[k]=S.get(k,0)+v.astype("f8")
    for k,v in S.items(): p,c=T[k]; b[p:p+4*c]=(v/len(F)).astype(np.float32).tobytes()
    open(sys.argv[1]+".t","wb").write(b); os.replace(sys.argv[1]+".t",sys.argv[1]); print(sys.argv[1],len(b),"bytes, the mean of",len(F))
