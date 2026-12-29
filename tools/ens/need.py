import sys,numpy as np
lst,done,out=sys.argv[1:4]; M=int(sys.argv[4]) if len(sys.argv)>4 else 34; L=np.loadtxt(lst,int,ndmin=2); N=set()
for k in L:
    a=np.maximum(k*192-M,0)//128; b=(k*192+191+M)//128
    for d in np.ndindex(*(b-a+1)): N.add(tuple((a+np.array(d)).tolist()))
D=set(map(tuple,np.loadtxt(done,int,ndmin=2).tolist())); M=sorted(N-D); print(len(N),"needed",len(M),"not at hand"); open(out,"w").writelines("%d %d %d\n"%m for m in M)
