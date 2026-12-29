# dist.py START NET ..: how far a net's weights have moved from the start, all and over groups, and the cosine between the moves of any two
import sys,os,numpy as np; sys.path.insert(0,"/root/maxb/tools"); from ckcheck import raw,rd,tensors
L=lambda f: {k:v.astype("f4") for k,v in tensors(raw(rd(f))).items()}; S=L(sys.argv[1]); K=[k for k in S if S[k].ndim>1]; n0=np.sqrt(sum(float((S[k]**2).sum()) for k in K)); D={}
for a in sys.argv[2:]: T=L(a); D[os.path.basename(a)[:-4]]=np.concatenate([(T[k]-S[k]).ravel() for k in K])
print("weights' length %.1f, %d tensors"%(n0,len(K)))
for n,d in D.items(): l=np.linalg.norm(d); print("%-10s moved %.4f of it "%(n,l/n0)+" ".join("%s %+.2f"%(m,float(d@e)/l/np.linalg.norm(e)) for m,e in D.items() if m!=n))
