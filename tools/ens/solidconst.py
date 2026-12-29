"""solidconst.py TRAIN.tsv FED LIST [--from S] [--solid N0,K,W] [--place .5] [--heads .2]: the loss of whole dense volumes (first24 --solid) by scroll, beside that of the best constant answer on the same cubes (one value for the map and one for the coarse heads, chosen over them all): a net that says nothing
about the place cannot do better than that. FED: the order the cubes were trained in (feed.py), from step S on (0). Hand labels (shells) stand apart, without the figure. A line a scroll: cubes, loss +- error, best constant, less it +- error; then the last by eighths of the list"""
import sys,re,collections,numpy as np
def main():
    a=sys.argv[1:]; g=lambda k,d: a[a.index(k)+1] if k in a else d; S=int(g("--from","0")); N0,K,W=map(float,g("--solid","5279045,142384,4").split(",")); PL=float(g("--place",".5")); HD=float(g("--heads",".2")); L=open(a[2]).read().splitlines(); F=np.fromfile(a[1],"<u4"); R=[]; n=[]
    for l in open(a[0]):
        v=l.split("\t"); i=int(v[0])-S-1
        if len(v)<14 or not 0<=i<len(F) or F[i]>=len(L): continue
        w=L[F[i]].split()[7]; n.append(re.search(r"/lab/dense/(\d+)",w)[1] if "/dense/" in w else "hand"); R.append([i,float(v[1]),*map(float,v[11:14])] if len(v)>13 else None)
    n=np.array(n); R=np.array(R); D=n!="hand"; i,y,N,T,B=R.T; v=(np.arange(1,2000)/4000)[:,None]; A=-np.log(v); C=-np.log(1-v); t,m,b=T[D],N[D],B[D]
    x=(W*t*A+(m-t)*C)/N0+PL*b*C/N0+1-(2*v*t+K)/(v*(m+b)+t+K); q=t/np.maximum(m+b,1); h=q*A+(1-q)*C; c,j=x.mean(1).argmin(),h.mean(1).argmin(); k=np.zeros(len(n)); k[D]=x[c]+4*HD*h[j]; print("best constant's answer %.3f, of the coarse heads %.3f"%(v[c,0],v[j,0]))
    e=lambda q: q.std()/max(len(q),1)**.5
    for s in sorted(set(n)):
        o=n==s; d=y[o]-k[o]; print("%-15s %5d cubes, loss %.3f +- %.3f"%(s,o.sum(),y[o].mean(),e(y[o]))+("" if s=="hand" else ", best constant %.3f, less it %+.3f +- %.3f"%(k[o].mean(),d.mean(),e(d))))
    d=y-k; print("less the best constant, by eighths: "+" ".join("%+.3f"%q[~np.isnan(q)].mean() if len(q) else "-" for q in np.array_split(np.where(D,d,np.nan),8)))
if __name__=="__main__": main()
