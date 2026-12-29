"""gtab.py [DIR]: the grain reading's table. f from why/ (m-9000-all.bin, now-seenx.bin, now-newx.bin), a, b, r from gr/: records in the lists' order found by place; scores per label volume, the mean over volumes, and the falls f - a, f - b, f - r with errors paired by windows"""
import sys,numpy as np; sys.path.insert(0,"/root/max/tools/ph1"); from unseen import D,auc,at5
def rec(fs,lst):
    x=np.concatenate([np.fromfile(f,D) for f in fs]); x=x[x["item"]<1000]; K={tuple(a):h for a,h in zip(x["at"].tolist(),x["h"])}; return [K.get(tuple(int(v)+32 for v in l.split()[:3])) for l in open(lst)]
W=[l.split() for l in open("gr/which.txt")]; few=[i for i,l in enumerate(open("gr/f.lst")) if l in set(open("gr/few.lst"))]; N=("m-9000","now"); R={}
for n in N:
    R[n,"f"]=rec(["why/m-9000-all.bin"] if n=="m-9000" else ["why/now-seenx.bin","why/now-newx.bin"],"gr/f.lst")
    for v in "ab": R[n,v]=[h if h is not None and h.sum() else None for h in rec([f"gr/{v}-{n}.bin"],f"gr/{v}.lst")]
    r=rec([f"gr/r-{n}.bin"],"gr/r.lst"); R[n,"r"]=[None]*len(W)
    for i,h in zip(few,r): R[n,"r"][i]=h
def table(I,V,t):
    ok=[i for i in I if all(R[n,v][i] is not None for n in N for v in V)]; print("missing:",{(n,v):sum(R[n,v][i] is None for i in I) for n in N for v in V if any(R[n,v][i] is None for i in I)}); G=[g for g in sorted({W[i][1] for i in ok}) if sum(W[i][1]==g for i in ok)>1 and sum(R[N[0],V[0]][i][0].sum() for i in ok if W[i][1]==g)>0]; rng=np.random.default_rng(1); S={}; B={}; O={}
    for n in N:
        for v in V:
            s=[];b=[];o=[]
            for g in G:
                m=[i for i in ok if W[i][1]==g]; h=np.array([R[n,v][i] for i in m]).astype(float); w=np.random.default_rng(len(m)).integers(0,len(m),(1000,len(m))); q=h.sum(0); z=np.stack([h[k].sum(0) for k in w]); s.append(auc(q[0],q[1])); b.append(auc(z[:,0],z[:,1])); o.append([100*q[0,128:].sum()/max(q[0].sum(),1),100*q[1,128:].sum()/max(q[1].sum(),1),100*at5(q[0],q[1])])
            S[n,v]=s; B[n,v]=np.array(b); O[n,v]=np.mean(o,0)
    print(f"\n{t}: {sum(W[i][1] in G for i in ok)} of {len(I)} places"); print("%-24s"%"",*(f"{n[:6]:>6s} {v}" for n in N for v in V))
    for j,g in enumerate(G): print("%-24s"%g.split("/")[-1][:-5],*("  %.3f "%S[n,v][j] for n in N for v in V))
    print("%-24s"%"mean",*("  %.3f "%np.mean(S[n,v]) for n in N for v in V)); print("%-24s"%"ink/blank/at 5 %",*("%d/%d/%d"%tuple(O[n,v].round()) for n in N for v in V))
    for n in N: print(n,"less f:",*(f"{v} {np.mean(S[n,v])-np.mean(S[n,'f']):+.3f}+-{np.nanstd((B[n,v]-B[n,'f']).mean(0)):.3f}" for v in V if v!="f"))
    print(N[0],"less",N[1]+":",*(f"{v} {np.mean(S[N[0],v])-np.mean(S[N[1],v]):+.3f}+-{np.nanstd((B[N[0],v]-B[N[1],v]).mean(0)):.3f}" for v in V))
A=range(len(W))
table([i for i in few],"fabr","places that lie in both scans, all"); table([i for i in few if W[i][0]=="seen"],"fabr","trained on (as fine windows)"); table([i for i in few if W[i][0]=="new"],"fabr","not reached"); table(list(A),"fab","all fine windows")
