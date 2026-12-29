"""flatjoins.py (run in the folder that holds s0139, t/rough.npy): which joins over breaks go to another sheet; a stricter rule chosen on every other 512 columns, read on the rest; the judge's own flicker inside single lines (docs/fibre.md, 13)"""
import sys, numpy as np; import os; B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[B+"/fib"]; from flatjudge import *; from scipy.ndimage import uniform_filter
D="s0139"; G=Ground(D,B+"/contest/0139-umb.txt"); M=np.array(json.load(open(B+"/../wind/maps-measured.json"))["PHerc0139"]["20250728140407"]["20261223220525"]); P=Pub("pub0139",G,M)
Z=dict(np.load(D+"/lines0.npz")); off,Q,J,js,good=Z["off"],Z["P"].astype("f8"),Z["J"],Z["js"],Z["good"]; I=np.memmap(D+"/pic0.u8","u1","r",shape=(5120,65536)); rag=uniform_filter(np.load("t/rough.npy").astype("f4"),(9,13))
c0,c1=Q[:,0]/8,Q[:,1]/8; X=G.lift(c1,c0); T=P.say(X,G,-1); a=G.ang(X); F=[]; Y=[]
def end(i,e):
    q=np.arange(off[i],off[i+1]); q=q[-14:] if e else q[:14]; k=np.isfinite(T[q])
    p=Q[q][:, :2]; d=(p[-1]-p[0]) if e else (p[0]-p[-1]); return (T[q][k],a[q][k],Q[off[i+1]-1 if e else off[i]],d/np.hypot(*d))
for (i,ei,j,ej),s in zip(J,js):
    (t0,a0,u,du),(t1,a1,v,dv)=end(i,ei),end(j,ej)
    if u[0]/8<512 or len(t0)<7 or len(t1)<7: continue
    w=np.median(a0); n0=np.median(t0-(a0-np.rint(a0-w))); n1=np.median(t1-(a1-np.rint(a1-w))); g=v[:2]-u[:2]; L=np.hypot(*g); g/=L; t=np.linspace(.2,.8,max(3,int(L)))[:,None]; m=np.rint(u[:2]+(v[:2]-u[:2])*t).astype(int); gr=np.mean([I[np.clip(m[:,1]+o,0,5119),m[:,0]] for o in range(-6,7,3)])
    cu=np.degrees(np.arccos(np.clip([du@g,-(dv@g)],-1,1))); mid=(u[:2]+v[:2])/16
    F.append([L*.009362,cu.max(),gr,abs(np.log(u[2]/v[2])),s[0],s[2],rag[int(np.clip(mid[1],0,639)),int(mid[0])],min(off[i+1]-off[i],off[j+1]-off[j])*8*.009362,good[i]&good[j],mid[0]]); Y.append(abs(n1-n0)>.5)
F,Y=np.array(F,"f8"),np.array(Y); N=["gap mm","angle","grey in the gap","width ratio","score","gap signal","ragged","shorter piece mm","both good"]; A=(F[:,9]//512).astype(int)%2==0; print(len(Y),"joins judged, wrong",Y.mean().round(3),"; choosing half",Y[A].mean().round(3),A.sum(),"other",Y[~A].mean().round(3))
from scipy.stats import rankdata
for k,n in enumerate(N): r=rankdata(F[:,k]); auc=(r[Y].mean()-(Y.sum()+1)/2)/(~Y).sum(); print(f"   {n}: right order {auc:.3f};",*[f"{np.mean(Y[q]):.3f}" for q in np.array_split(np.argsort(F[:,k],kind='stable'),5)],"by fifths, from",*np.percentile(F[:,k],[0,20,40,60,80,100]).round(2))
# rule: gap at most a, angle at most b, ragged at most c, score at least d; the most joins kept at .04 and less wrong on the choosing half
best=None
for g in (.2,.3,.45,.7,2):
    for an in (4,7,11,16,90):
        for rg in (0,.02,.05,1):
            for sc in (0,.4,.5,.6):
                for gl in (0,60,70):
                    k=(F[:,0]<=g)&(F[:,1]<=an)&(F[:,6]<=rg)&(F[:,4]>=sc)&(F[:,2]>=gl); q=k&A
                    if q.sum()>50 and Y[q].mean()<=.04 and (best is None or q.sum()>best[0]): best=(q.sum(),g,an,rg,sc,gl,k)
if best: n,g,an,rg,sc,gl,k=best; h=k&~A; e=np.sqrt(Y[h].mean()*(1-Y[h].mean())/h.sum()); print("rule: gap <=",g,"mm, angle <=",an,"ragged <=",rg,"score >=",sc,"grey >=",gl,": keeps",(n/A.sum()).round(2),"wrong",Y[k&A].mean().round(3),"; other half keeps",(h.sum()/(~A).sum()).round(2),"wrong",Y[h].mean().round(3),"+-",e.round(3))
else: print("no rule reaches .04")
np.savez("t/joins.npz",F=F,Y=Y)
# the judge's own flicker: the same two windows with a gap of .2 mm inside single lines, where nothing is joined
f=[];w0=[]
for i in np.flatnonzero(good):
    q=np.arange(off[i],off[i+1])
    if Q[q[0],0]/8<512 or len(q)<32: continue
    for s in range(0,len(q)-31,16):
        x,y=q[s:s+14],q[s+17:s+31]; kx,ky=np.isfinite(T[x]),np.isfinite(T[y])
        if kx.sum()<7 or ky.sum()<7: continue
        w=np.median(a[x][kx]); r=lambda z,k:np.median(T[z][k]-(a[z][k]-np.rint(a[z][k]-w))); f.append(abs(r(y,ky)-r(x,kx))>.5); w0.append(Q[q[s+15],0]/8)
f=np.array(f); print("inside single lines, same windows, no break:",len(f),"changes",f.mean().round(4)); w0=np.array(w0); bad=(w0>2050)&(w0<2900); b2=(F[:,9]>2050)&(F[:,9]<2900); print("outside columns 2050..2900: single",f[~bad].mean().round(4),"joins",Y[~b2].mean().round(4),"; inside",f[bad].mean().round(3),Y[b2].mean().round(3))
