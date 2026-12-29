"""cover6.py: is every file of MANIFEST, with its size, in the newest tar that holds its name (now-*.idx.gz in order; else the lab tars' lists save/idx)?"""
import gzip,glob,os
def rd(f):
    d=""
    for l in gzip.open(f,"rt"):
        l=l.rstrip("\n")
        if l.startswith("/"): d=l[1:]; continue
        b,a,n,c=l.split("\t"); yield (d+"/"+b if d else b),int(n)
S={}
for f in sorted(glob.glob("/root/arm/save/idx/*.idx.gz")):
    for p,n in rd(f): S["/root/"+(p if p.startswith(("lab/","arm/")) else "lab/"+p)]=n
print(len(S),"files in the lab tars' lists")
for f in sorted(glob.glob("/root/arm/save/now-*.idx.gz")):
    for p,n in rd(f): S["/root/"+p]=n
m=b=0; X=[]
for l in open("/root/arm/save/MANIFEST"):
    p,n=l.rstrip("\n").split("\t")
    if p not in S: m+=1; X.append(p)
    elif S[p]!=int(n): b+=1; X.append(p)
print("missing",m,"other size",b,X[:4])
import collections,time; C=collections.Counter(); D=collections.defaultdict(list)
for p in X:
    t=os.stat(p).st_mtime; C[time.strftime("%m-%d %H",time.gmtime(t)),"/".join(p.split("/")[2:4])]+=1; D[time.strftime("%m-%d %H",time.gmtime(t))].append(p)
for k in sorted(C)[-25:]: print(k,C[k],D[k[0]][0][:90])
