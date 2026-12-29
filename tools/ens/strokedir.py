"""strokedir.py NAME KIND ..: is the readers' ink found less well where the stroke runs one way, and does the net's answer on blank ground run with the weave (28 December: on 1447's letters the arcs above and below stand, the uprights nearly don't)
  pts NAME PTS.npz READERS_PREFIX UM NET=OUT.npy ..      as strokejudge.py's: places of 4.4 to 4.8 mm, a point every 4 voxels
  pic NAME PIC.npz TARGET_KEY UM NET=KEY|FILE@KEY ..     one picture
Direction: of the ridge of the readers' mean (structure tensor, gradient over .07 mm, gathered over .2 mm), 0 along the winding, 90 along the scroll's axis, 45 and 135 the two slants (as the strip lies in the file; its mirror image swaps them); where one direction holds under a third more than the other (coherence under .35): round. Sure ink: over .5 of the stretched mean (.276 to .760). A net's threshold: where it marks 5 % of the readers' blank. By direction: the area, the readers' mean value, the net's mean answer, the share found, and the net's answer less what it says of ink that the readers call equally strong whatever its direction. Errors: places drawn 400 times
Blank ground (.05 and less, .3 mm from any ink over .3): the share of a map's gradient energy that lies along the axis; .5: no direction, over it: the map's marks run along the winding (with the fibres of the written face)"""
import sys,numpy as np
from scipy import ndimage as nd
NAME,KIND=sys.argv[2],sys.argv[1]; LO,HI=.276,.760; rg=np.random.default_rng(1)
def fill(x,m,s): b=nd.gaussian_filter(m.astype("f4"),s,truncate=3); return nd.gaussian_filter(np.where(m,x,0).astype("f4"),s,truncate=3)/np.maximum(b,1e-3)
def tensor(x,m,g,i):
    f=np.where(m,x,fill(x,m,i)); gy=nd.gaussian_filter(f,g,order=(1,0)); gx=nd.gaussian_filter(f,g,order=(0,1)); k=nd.binary_erosion(m,iterations=2); a,b,c=(nd.gaussian_filter(np.where(k,v,0),i) for v in (gx*gx,gy*gy,gx*gy))
    d=np.hypot(a-b,2*c); return (np.degrees(.5*np.arctan2(2*c,a-b))+90)%180, d/np.maximum(a+b,1e-12), gx*gx*k, gy*gy*k   # (direction of the ridge, against x)
if KIND=="pts":
    Z=np.load(sys.argv[3]); um=float(sys.argv[5])*4e-3; rc=Z["rc"]; b,g=np.unique(rc//64,axis=0,return_inverse=True); g=g.ravel(); y,x=(np.floor((rc%64)*2).astype(int)).T
    def pic(v): o=np.zeros((len(b),128,128),v.dtype); o[g,y,x]=v; return o
    R=[pic(np.load(f"{sys.argv[4]}-{n}.npy")) for n in ("v3","v4","st")]; Y={a.split("=")[0]:pic(np.load(a.split("=",1)[1])) for a in sys.argv[6:]}; M=np.all([r>0 for r in R]+[v>0 for v in Y.values()],0); T=np.mean([(r.astype("f4")-1)/254 for r in R],0)
    for i,n in enumerate(("V3","V4","Studio")): Y["one: "+n]=R[i]
    keep=M.mean((1,2))>.2; T,M=T[keep],M[keep]; Y={k:v[keep] for k,v in Y.items()}; OTH={"one: "+n:np.mean([(R[j][keep].astype("f4")-1)/254 for j in range(3) if j!=i],0) for i,n in enumerate(("V3","V4","Studio"))}
else:
    Z=np.load(sys.argv[3]); um=float(sys.argv[5])*1e-3; key=lambda k: np.load(k.rsplit("@",1)[0])[k.rsplit("@",1)[1]] if "@" in k else Z[k]; t=Z[sys.argv[4]]; Y={a.split("=")[0]:key(a.split("=",1)[1])[None] for a in sys.argv[6:]}; M=np.all([t>0]+[v[0]>0 for v in Y.values()],0)[None]; T=((t.astype("f4")-1)/254)[None]; OTH={}
def study(T,names):
    D=[tensor(T[i],M[i],.07/um,.2/um) for i in range(len(T))]; A=np.stack([d[0] for d in D]); C=np.stack([d[1] for d in D]); s=(T-LO)/(HI-LO); ink=(s>.5)&M; bl=(s<=.05)&M
    q=np.where(C<.35,8,np.round(A/22.5).astype(int)%8); G=np.broadcast_to(np.arange(len(T))[:,None,None]*10**6,T.shape).copy(); n=int(round(4.8/um))
    if len(T)==1: yy,xx=np.indices(T.shape[1:]); G=(yy//n*1000+xx//n)[None]
    u,G=np.unique(G[ink],return_inverse=True); W=np.array([np.bincount(rg.integers(0,len(u),len(u)),minlength=len(u)) for _ in range(400)]+[np.ones(len(u))],float); Q=q[ink]; t=T[ink]; tb=np.digitize(t,np.quantile(t,np.linspace(0,1,13)[1:-1]))
    S=lambda v: np.stack([np.bincount(G[Q==k],v[Q==k],len(u)) for k in range(9)]+[np.bincount(G,v,len(u))]); N=W@S(np.ones(len(t))).T; f=lambda v: (lambda e: (e[-1],e[:-1].std(0)))((W@S(v).T)/np.maximum(N,1e-9))
    out={}; r=f(t); fl=lambda e,p="%.2f": " ".join((p+"+-%.2f")%(a,b) for a,b in zip(*e))
    print("  %-24s %s"%("","".join("%-11s"%x for x in ("0 level","22","45","67","90 upright","112","135","157","round","all")))); print("  %-24s %s"%("area, cm2","".join("%-11.2f"%x for x in N[-1]*um*um/100))); print("  %-24s %s"%("readers' mean",fl(r)))
    for k in names:
        y=(Y[k].astype("f4")-1)/254; c=np.quantile(y[bl],.95); v=y[ink]; m=np.bincount(tb,v,12)/np.maximum(np.bincount(tb,minlength=12),1); e=f((v>c)*1.); print("  %-24s %s"%(k+", answer",fl(f(v)))); print("  %-24s %s"%(k+", found",fl(e))); print("  %-24s %s"%(k+", less its due",fl(f(v-m[tb]),"%+.2f")))
        P=W@S((v>c)*1.).T/np.maximum(N,1e-9); up,lv=[(P[:,j]*N[:,j]).sum(1)/N[:,j].sum(1) for j in ([3,4,5],[0,1,7])]; d=up-lv; print("  %-24s upright (67 to 112) less level (157 to 22): %+.3f +- %.3f"%("",d[-1],d[:-1].std()))
print(f"{NAME}: {len(T)} pictures, {M.sum()*um*um/100:.1f} cm2, a point {um*1e3:.0f} um"); study(T,[k for k in Y if not k.startswith("one")])
for k,o in OTH.items(): print(k,"against the other two"); study(o,[k])
s=(T-LO)/(HI-LO); far=np.stack([~nd.binary_dilation((s[i]>.3)&M[i],iterations=int(round(.3/um))) for i in range(len(T))]); bl=(s<=.05)&M&far
print(f"  blank ground, {bl.sum()*um*um/100:.1f} cm2: share of the gradient along the axis (over .5: marks run along the winding), at .035, .07 and .15 mm")
for k,v in [("readers' mean",T)]+[(k,(v.astype("f4")-1)/254) for k,v in Y.items()]:
    o=[]
    for g in (.035,.07,.15):
        E=np.array([[(e*bl[i]).sum() for e in tensor(v[i],M[i],g/um,.2/um)[2:]] for i in range(len(T))]); 
        if len(T)>1: w=np.array([np.bincount(rg.integers(0,len(T),len(T)),minlength=len(T)) for _ in range(300)]); x=w@E; o.append("%.3f +- %.3f"%(E[:,1].sum()/E.sum(),(x[:,1]/x.sum(1)).std()))
        else: o.append("%.3f"%(E[:,1].sum()/E.sum()))
    print("  %-24s %s"%(k,"   ".join(o)),"  mean there %.3f"%v[bl].mean())
