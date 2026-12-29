# drawnlist.py HAND.lst OUT.lst NAME=PATTERN,N ..: a judge of drawn ink on scrolls that both arms of a comparison leave out: N windows a scroll of the hand labels' windows on the scan that holds most of them, those with the most drawn ink first, no two scored cores (192 cells of 9.6 um) overlapping; written scroll by scroll in the order given (unseen.py --of NAME,..); fetches the scan's chunks and marks them as the looks' own (SCAN.done), so that no feeder drops them
import sys,os,collections,numpy as np; sys.path.insert(0,"/root/arm"); import feed; from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/root/arm/pub'); from drawnarea import one as one2; from concurrent.futures import ProcessPoolExecutor; EX2=ProcessPoolExecutor(10)
L=[l.rstrip("\n") for l in open(sys.argv[1]) if l.strip()]; R=dict(l.split()[:2] for l in open("/root/arm/p7/remote.txt") if len(l.split())>=2); out=[]; need=collections.defaultdict(set); g=np.random.default_rng(29)
for a in sys.argv[3:]:
    n,q=a.split("="); pat,N=q.split(","); W=[l for l in L if pat in l.split()[7]]; sc=collections.Counter(l.split()[4] for l in W).most_common(1)[0][0] if ":" not in pat else None; W=[l for l in W if l.split()[4]==sc]; um=float(W[0].split()[6]); c=192*9.6/um; P=np.array([l.split()[:3] for l in W],float); take=[]
    ar=np.array([x[1] for x in EX2.map(one2,W,chunksize=8)]); w=ar[:,0]+.15*ar[:,1]
    for i in np.argsort(-w):
        if w[i]<=0: break
        if all((abs(P[i]-P[j])>=c).any() for j in take): take.append(i)
        if len(take)>=int(N): break
    out+=[W[i] for i in take]; d=int(W[0].split()[3])
    for i in take:
        o=P[i].astype(int); lo,hi=np.maximum(o-31,0)//128,(o+d+31)//128; need[sc]|={(z,y,x) for z in range(lo[0],hi[0]+1) for y in range(lo[1],hi[1]+1) for x in range(lo[2],hi[2]+1)}
    print(n,len(W),"windows on",sc.split("/")[3][:14],um,"->",len(take),"disjoint, ink %.2f cm2, blank %.2f"%tuple(ar[take].sum(0)),flush=True)
open(sys.argv[2],"w").write("\n".join(out)+"\n"); EX=ThreadPoolExecutor(24)
for s,C in need.items():
    a=feed.Arr(s,R[s]); m=[0]
    def one(p):
        try: a.fetch([p])
        except feed.Missing: m[0]+=1
    C=[p for p in sorted(C) if all((p[k]*128<a.shape[k]) for k in range(3))]; b=s.split("/"); f="/root/scans/"+b[3]+(".done" if b[4]=="0" else f".{b[4]}.done"); S=set(tuple(int(v) for v in l.split()) for l in open(f)) if os.path.exists(f) else set(); list(EX.map(one,[p for p in C if p not in S])); open(f,"a").write("".join("%d %d %d\n"%p for p in C if p not in S)); print(b[3][:14],b[4],len(C),"chunks,",m[0],"not in the scan",flush=True)
print("DRAWNLIST done")
