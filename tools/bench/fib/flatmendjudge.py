"""mendjudge.py C0 C1: is the pulled strip (p1) better than the strip as it lies (0), and the two controls (p2 sign turned, p3 laid 3 mm further on)? docs/fibre.md, 13, mending"""
import sys, os, numpy as np; B=os.path.expanduser("~/max-wt/fibre/tools/bench"); sys.path[:0]=[B+"/fib"]; from flatjudge import *; from scipy.ndimage import maximum_filter1d
C0,C1=int(sys.argv[1]),int(sys.argv[2]); D="s0139"; rr=np.random.default_rng(3); K=["0","p1","p2","p3"]; NM={"0":"as it lies","p1":"pulled","p2":"sign turned","p3":"laid 3 mm on"}
def bs(v,b,f=np.mean):
    u=np.unique(b); ix=[np.flatnonzero(b==x) for x in u]; return np.std([f(v[np.concatenate([ix[i] for i in rr.integers(0,len(u),len(u))])]) for _ in range(300)],0)
Z=np.load(D+"/gaps.npz"); R=Z["R"]; E=list(Z["E"]); n=len(E); c={e:R[:,6+i] for i,e in enumerate(E)}; b=(R[:,0]//1024*10+R[:,1]//1024).astype(int); oth=[e for e in E if e in("-4","-2","2","4")]; own=c["0"]<.4
print(f"{len(R)} gaps of the strip as it lies, {own.sum()} of them without the net's word there")
if oth: M=np.max([c[e] for e in oth],0); ours=own&(M>=.4); print("ours:",round(ours.mean(),3))
for k in K[1:]:
    x=(c[k]>=.4).astype(float); s=f"{NM[k]}: closes {x[own].mean():.3f} +- {bs(x[own],b[own]):.3f} of all gaps"
    if oth: s+=f", {x[ours].mean():.3f} +- {bs(x[ours],b[ours]):.3f} of ours, {x[own&~ours].mean():.3f} of the covered"
    print(s)
# opened: along the single lines, where the net has the fibre now
H,W=5120,65536; S={k:maximum_filter1d(np.asarray(np.memmap(f"{D}/seen{k}.u8","u1","r",shape=(2,H,W))[0][:,C0*8:C1*8]),13,axis=0) for k in K}; L=np.load(f"{D}/lines0-{C0}.npz"); off,Q=L["off"],L["P"]; x=[];y=[]
for i in np.flatnonzero(L["good"]): q=Q[off[i]:off[i+1]]; t=np.arange(q[0,0]+8,q[-1,0]-8,8); x.append(t); y.append(np.interp(t,q[:,0],q[:,1]))
x,y=np.concatenate(x)-C0*8,np.concatenate(y); k=(x>=0)&(x<(C1-C0)*8); x,y=np.rint(x[k]).astype(int),np.rint(y[k]).astype(int); b2=x//1024*10+y//1024; s0=S["0"][y,x]>=102
for k in K[1:]: v=(S[k][y,x]<102).astype(float)[s0]; print(f"{NM[k]}: loses the fibre at {v.mean():.3f} +- {bs(v,b2[s0]):.3f} of the way of the lines it had")
# lengths
def mid(v): s=np.sort(v); return s[np.searchsorted(np.cumsum(s),s.sum()/2)]
for k in K:
    f=f"{D}/lines{k}-{C0}.npz"; f=f if os.path.exists(f) else f"{D}/lines{k}.npz"; L=np.load(f); off,Q=L["off"],L["P"]; l=[];bl=[]
    for i in np.flatnonzero(L["good"]):
        q=Q[off[i]:off[i+1]]
        if C0*8<=q[0,0]<C1*8: l.append(np.hypot(*np.diff(q[:,:2],axis=0).T).sum()*MM); bl.append(q[len(q)//2,0]//1024*10+q[len(q)//2,1]//1024)
    l,bl=np.array(l),np.array(bl); A=(C1-C0)*640*(8*MM/10)**2; J=L["J"]; print(f"{NM[k]}: {len(l)} single lines, {l.sum()/10/A:.2f} cm a cm2, middle of the way {mid(l):.2f} +- {bs(l,bl,mid):.2f} mm")
# wrong steps along rows
G=Ground(D,B+"/contest/0139-umb.txt"); M=np.array(json.load(open(B+"/../wind/maps-measured.json"))["PHerc0139"]["20250728140407"]["20261223220525"]); P=Pub("pub0139",G,M); m=np.nan_to_num(np.load(D+"/mend.npy"))[...,None]
for k,Y in (("0",G.X),("p1",G.X+G.N*m),("p2",G.X-G.N*m),("p3",G.X+G.N*np.roll(m,40,0))):
    U=[Y[r,C0:C1].astype("f8") for r in range(2,640,4)]; U=[u[np.isfinite(u[:,0])] for u in U]; f=Lines(G,[u for u in U if len(u)>50]); T=P.say(f.X,G,-1); w=wrong(G,f,T); g=lambda q:w[q,0].sum()/w[q,1].sum()*10; q=np.arange(len(w)); print(f"{NM[k]}: wrong steps along rows {g(q):.3f} +- {boot(g,q//8):.3f} a cm; a published winding within 40 um at {np.isfinite(T).mean():.3f}; its cells off their neighbours' middle by over 1 voxel along the normal {0 if k=='0' else np.mean(abs(np.diff(m[:,C0:C1,0],axis=1))>1):.3f}",flush=True)
