"""blend.py OUT.nwc A.nwc B.nwc W: weights W of the way from A to B (a net and what it became by more teaching; never two that began apart): the net's own and the averaged weights ("ink.", "ema."); the optimiser's running means and the step are B's, so that training can go on from it"""
import os,re,sys,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/../ph2"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); from avg import at; from ckcheck import raw,rd
o,a,b,w=sys.argv[1:5]; w=float(w); A=raw(rd(a)); B=bytearray(raw(rd(b))); S,T=at(A),at(B); K=[k for k in T if re.fullmatch(r"(ink|ema)\.\d+",k)]; assert len(K)>1 and all(k in S and S[k][1]==T[k][1] for k in K),"other tensors"
d=n=0
for k in K:
    x=np.frombuffer(A,np.float32,T[k][1],S[k][0]).astype("f8"); p,c=T[k]; y=np.frombuffer(B,np.float32,c,p).astype("f8"); d+=((y-x)**2).sum(); n+=(x**2).sum(); B[p:p+4*c]=(x+w*(y-x)).astype(np.float32).tobytes()
open(o+".t","wb").write(B); os.replace(o+".t",o); print(o,len(K),"tensors, B off A by %.3f of A's length, %g of the way"%((d/n)**.5,w))
