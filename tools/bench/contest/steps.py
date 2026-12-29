import sys, collections
S,W,UM=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); f=lambda v: float(v) if v not in("nan","") else -1
L=[l.rstrip("\n").split("\t") for l in open(f"/root/{S}/lay/levelsteps.tsv")][1:]
T=[(abs(float(l[0])),f(l[4])*8e-5*UM/10*1,2*f(l[6])) for l in L if f(l[4])<W]
print("steps over 3 mm:",len(T),"over 5:",sum(s[0]>5 for s in T),"over 10:",sum(s[0]>10 for s in T),"by m:",[sum(k<=s[1]<k+1 for s in T) for k in range(14)],"z in voxels:",[(k*2000,sum(k*2000<=s[2]<k*2000+2000 for s in T)) for k in range(12)],"z not known",sum(s[2]<0 for s in T))
