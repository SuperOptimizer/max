"""meanof.py OUT.nwc CKPT..: the mean of several saves' averaged weights (tensors ema.*), for infer and first24 score: what the net knows with the full rate's swing taken out"""
import struct,sys,os; import numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); from ckcheck import raw,rd
S={}; F=sys.argv[2:]
for f in F:
    b=raw(rd(f)); n=struct.unpack("<I",b[12:16])[0]; p=16; m=0
    for _ in range(n):
        a=p; k=struct.unpack("<I",b[p:p+4])[0]; name=b[p+4:p+4+k].decode(); p+=4+k; rk=struct.unpack("<I",b[p+4:p+8])[0]; sh=struct.unpack(f"<{rk}q",b[p+8:p+8+8*rk]); p+=8+8*rk; c=int(np.prod(sh)) if rk else 1
        if name.startswith("ema."):
            v=np.frombuffer(b,"<f4",c,p); m+=1
            if name in S: S[name][1]+=v
            else: S[name]=[b[a:p],v.astype("f8")]
        p+=4*c
    end=b[p:]; assert m==len(S),(f,m,len(S))
open(sys.argv[1],"wb").write(b[:12]+struct.pack("<I",len(S))+b"".join(h+(v/len(F)).astype("<f4").tobytes() for h,v in S.values())+end); print(sys.argv[1],len(S),"tensors, the mean of",len(F))
