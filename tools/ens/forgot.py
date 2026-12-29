"""forgot.py ALL.tsv RUN/train.tsv BEFORE.lst,.. PART.lst,.. [MIN 500]: is a source forgotten? For every papyrus and kind of label: its share of the crops in the run before and in this one, and the loss on its own training crops in the first and in the last part of this run, with the standard error of the mean; under MIN crops in either, the first half of the parts against the second. "worse": over two errors of the difference. A part draws the pieces least seen, so first and last are other pieces: a difference is a sign, the held-out boxes are the proof"""
import sys,collections,numpy as np
sys.path[:0]=["/root/maxn/tools/ens","/root/maxn/tools/ph2","/root/ph2"]; from pieces import pap
rd=lambda f:[l.rstrip("\n") for l in open(f)]; MIN=int((sys.argv+["500"])[5]) if len(sys.argv)>5 else 500; W={}
for l in open(sys.argv[1]): k,s,_,_,m=l.rstrip("\n").split("\t"); W[m]=(pap(s),"mean" if k=="rows" else k)
def who(m):
    if m in W: return W[m]
    s=m.split()[7].split("/")[-1]; return ("not in all.tsv now","")   # (pieces that have since been taken out)
B=[who(m) for f in sys.argv[3].split(",") for m in rd(f)]; P=[[who(m) for m in rd(f)] for f in sys.argv[4].split(",")]; A=sum(P,[]); lo=np.full(len(A),np.nan)
for l in open(sys.argv[2]):
    t=l.split("\t")
    if len(t)>=16 and int(t[0])<=len(A): lo[int(t[0])-1]=float(t[1])
part=np.concatenate([np.full(len(p),i) for i,p in enumerate(P)]); cb,ca=collections.Counter(B),collections.Counter(A); K=np.array([w[0]+"/"+w[1] for w in A]); n=len(P); T=[]
for w in set(ca)|set(cb):
    q=(K==w[0]+"/"+w[1])&np.isfinite(lo); a,b=lo[q&(part==0)],lo[q&(part==n-1)]; how="part 0, part %d"%(n-1)
    if min(len(a),len(b))<MIN: a,b=lo[q&(part<n/2)],lo[q&(part>=n/2)]; how="halves"
    T.append((w,cb[w]/len(B),ca[w]/len(A),a,b,how))
print("source            share before  now    crops       loss first          loss last           change            by")
for w,sb,sa,a,b,how in sorted(T,key=lambda x:(x[2]>=x[1],-x[1])):
    if len(a)<2 or len(b)<2: print("%-18s %.4f %.4f  %5d %5d  too few"%("/".join(w)[:18],sb,sa,len(a),len(b))); continue
    f=lambda x:(x.mean(),x.std(ddof=1)/len(x)**.5); (x,ex),(y,ey)=f(a),f(b); e=(ex**2+ey**2)**.5; few=" (under %d crops)"%MIN if min(len(a),len(b))<MIN else ""
    print("%-18s %.4f %.4f  %5d %5d  %.3f +- %.3f   %.3f +- %.3f   %+.3f +- %.3f  %s%s%s"%("/".join(w)[:18],sb,sa,len(a),len(b),x,ex,y,ey,y-x,e,how,few,"  WORSE" if y-x>2*e else ""))
