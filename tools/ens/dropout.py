"""dropout.py PART.lst ALL.tsv PATTERN NEWPART.lst NEWALL.tsv [SEED 71]: a papyrus leaves a run between two parts. The pieces whose line matches PATTERN go out of ALL.tsv; their crops in the drawn PART.lst are replaced, place by place, by other pieces of the same source (volumes named SRC-*), unseen in the
part and in the lists of PAST (commas between), whose chunks are at hand (SCANS/*.done), drawn by lot with their labelled cells as weight. PART and ALL themselves are left as they are: check the new ones (near.py, labelnets.py, havit.py), then move them into place."""
import sys,os,re,collections,numpy as np
part,src,pat,outp,outa=sys.argv[1:6]; X=re.compile(pat); r=np.random.default_rng(int((sys.argv+["71"])[6]) if len(sys.argv)>6 else 71); S=os.environ.get("SCANS","/root/scans"); SRC=os.environ.get("SRC","atlas")
L=[l.rstrip("\n") for l in open(part)]; A=open(src).read().splitlines(); keep=[l for l in A if not X.search(l)]; gone=[i for i,l in enumerate(L) if X.search(l)]
seen=set(L); [seen.update(l.rstrip("\n") for l in open(f)) for f in os.environ.get("PAST","").split(",") if f]
C=[(float(t[2]),t[4]) for t in (l.split("\t") for l in keep) if t[1].startswith(SRC+"-") and t[4] not in seen and float(t[2])>4000]; H={}
def here(l):
    w=l.split(); n=w[4].split("/")[-2]
    if n not in H: f=f"{S}/{n}.done"; H[n]=set(map(tuple,np.loadtxt(f,int,ndmin=2).tolist())) if os.path.exists(f) else set()
    o=np.array(w[:3],int); d=int(w[3]); a=np.maximum(o-32,0)//128; e=(o+d+31)//128; return all((z,y,x) in H[n] for z in range(a[0],e[0]+1) for y in range(a[1],e[1]+1) for x in range(a[2],e[2]+1))
new=[]
for i in np.argsort(-np.log(r.random(len(C)))/np.array([c[0] for c in C])):
    if len(new)==len(gone): break
    if here(C[i][1]): new.append(C[i][1])
assert len(new)==len(gone),(len(new),len(gone),"too few pieces at hand")
for i,l in zip(gone,new): L[i]=l
open(outp,"w").writelines(l+"\n" for l in L); open(outa,"w").writelines(l+"\n" for l in keep)
print(f"{len(gone)} crops replaced of {len(L)}, out of {len(C)} unseen pieces; {len(A)-len(keep)} pieces of {len(A)} gone from {os.path.basename(src)}; left in both: {sum(bool(X.search(l)) for l in L+keep)}"); print("the new ones:",dict(collections.Counter(l.split()[7].split("/")[-1] for l in new).most_common(30)))
