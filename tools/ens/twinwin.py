"""twinwin.py ALL.tsv WORD TEACH.npz N PLACES.out BLOCKS.out: windows of taught hand pieces (label volume named WORD) that the readers' surface runs through, at most N, those with the most labelled nodes of both kinds first; ALL.tsv: kind, set, .., the crop's line. PLACES: the crops' lines as ceilflat.py takes them; SCAN=.. in the environment: only pieces of that scan. BLOCKS: the scan's blocks of 192^3 round the surface there, for infer --list"""
import sys,numpy as np
import os
from numcodecs import Zstd
Z=Zstd()
def at(v,q):   # a volume of chunks of 128^3 at whole voxels q, chunk by chunk
    u,i=np.unique(q//128,axis=0,return_inverse=True); i=i.ravel(); o=np.zeros(len(q),np.uint8); by=np.argsort(i,kind="stable"); e=np.r_[0,np.cumsum(np.bincount(i,minlength=len(u)))]
    for j,c in enumerate(u):
        f=v+"/"+".".join(map(str,c))
        if (c<0).any() or not os.path.exists(f): continue
        s=by[e[j]:e[j+1]]; o[s]=np.frombuffer(Z.decode(open(f,"rb").read()),np.uint8).reshape(128,128,128)[tuple((q[s]-c*128).T)]
    return o
al,word,f,N,o1,o2=sys.argv[1:7]; m=np.load(f)["mesh"].astype(np.float64); ok=(m>0).all(-1); ga,gb=[np.gradient(np.where(ok[...,None],m,np.nan),axis=i) for i in (0,1)]; n=np.cross(ga,gb); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; k=ok&np.isfinite(n).all(-1); P=m[k]; V=n[k]
L=[]; 
for l in open(al):
    c=l.rstrip("\n").split("\t")
    if c[0] in ("hand","p4") and word in c[1] and os.environ.get("SCAN","") in c[-1]: L.append(c[-1])
L=sorted(set(L)); t0=L[0].split(); A=np.array(t0[8:20],float).reshape(3,4)
z=np.zeros(len(P),np.uint8)
for d in (0,-1,1,-2,2): x=at(t0[7],np.floor(P+d*V+.5).astype(int)); c=(z==0)&(x>0)&(x!=2); z[c]=x[c]
s=np.flatnonzero(z); P=P[s]; ink=z[s]>127; print(word,len(L),"pieces; labelled nodes",len(s),"ink",ink.sum()); W=[]
for l in L:
    t=l.split(); A=np.array(t[8:20],float).reshape(3,4); d=int(t[3]); U=(P-A[:,3])@np.linalg.inv(A[:,:3]).T; lo=np.array(t[:3],int)+32; i=((U>=lo)&(U<lo+d-64)).all(1)
    if i.sum()>=8: W.append((l,np.flatnonzero(i),U))
left=np.ones(len(P),bool); O=[]; B=set()
while W and len(O)<int(N):
    g=[(left[i]&ink[i]).sum()*3+(left[i]&~ink[i]).sum() for _,i,_ in W]; j=int(np.argmax(g))
    if g[j]<8: break
    l,i,U=W.pop(j); left[i]=False; O.append(l); lo=np.array(l.split()[:3],int)+32; w=int(l.split()[3])-64; M=m[ok]; A=np.array(l.split()[8:20],float).reshape(3,4); Q=(M-A[:,3])@np.linalg.inv(A[:,:3]).T; Q=Q[((Q>lo-24)&(Q<lo+w+24)).all(1)]
    st=float(l.split()[6]); r=max(4,int(np.ceil(120/st)));   # 4 voxels before and behind, and half a node of the mesh round it
    for a in (-r,0,r):
        for b in (-r,0,r):
            for c in (-r,0,r): B.update(map(tuple,(np.clip(Q+np.array([a,b,c]),lo-5,lo+w+4)//192).astype(int)))
print(len(O),"windows hold",(~left).sum(),"of them; blocks",len(B)); open(o1,"w").writelines(l+"\n" for l in O); open(o2,"w").writelines("%d %d %d\n"%b for b in sorted(B))
