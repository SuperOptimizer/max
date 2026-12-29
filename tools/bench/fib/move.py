"""move.py IN.xyz.f4 FACES.i16 OUT [SIGN SHIFT]: the strip moved on to its written face (docs/fibre.md, 15): OUT.xyz.f4; OUT.d.i1 the move along the normal in 1/8 voxel (into the sheet plus), OUT.k.u8: 1 by an edge of its own, 2 by its neighbours (no edge in the scan), 3 bridged (no papyrus read there), 0 nothing.
   SIGN -1: the move turned round, SHIFT n: laid n nodes further along the rows (the controls). MID (voxels; the strip's own middle depth when not given); ROWS=a:b: only these rows, OUT is then so high, and OUT.0.xyz.f4 the same rows as they were"""
import sys, os, numpy as np, warnings; warnings.simplefilter("ignore")
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter, median_filter
F0,FA,OUT=sys.argv[1:4]; SG=int(sys.argv[4]) if len(sys.argv)>4 else 1; SH=int(sys.argv[5]) if len(sys.argv)>5 else 0; h,w=2768,133039; ST=2048; R=80; r0,r1=(int(v) for v in os.environ.get("ROWS","0:%d"%h).split(":")); p0,p1=max(r0-R,0),min(r1+R,h); hh=r1-r0
X=np.memmap(F0,"f4","r",shape=(h,w,3)); A=np.memmap(FA,"<i2","r",shape=(h,w,4))
def read(a,b):
    q=np.asarray(A[p0:p1,a:b]); n=(q[...,3]&255).astype("f4"); k=n>0; m=np.maximum(n,1); return np.where(k,q[...,0]/32/m,np.nan),np.where(k,q[...,1]/100/m,np.nan)
def middle():
    v=[]
    for a in range(0,w,8192): f,e=read(a,min(a+512,w)); v.append(f[(e>.3)])
    return float(np.median(np.concatenate(v)))
def normals(x):
    k=np.isfinite(x[...,0]); s=.75; g=gaussian_filter(k.astype("f4"),s); p=np.stack([gaussian_filter(np.where(k,x[...,d],0),s) for d in range(3)],-1)/np.maximum(g,1e-3)[...,None]; p[~k]=np.nan
    def df(p,ax):
        a=np.roll(p,-1,ax); b=np.roll(p,1,ax); i=[slice(None)]*3; i[ax]=-1; a[tuple(i)]=np.nan; i[ax]=0; b[tuple(i)]=np.nan; return np.where(np.isfinite(a),a,p)-np.where(np.isfinite(b),b,p)
    u,v=df(p,1),df(p,0); n=np.cross(u,v); return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
def part(z):
    a,mid=z; b=min(a+ST,w); lo,hi=max(a-R,0),min(b+R,w); x=np.asarray(X[p0:p1,lo:hi]).astype("f8"); ok=np.isfinite(x[...,0])
    j=np.clip(np.arange(lo,hi)-SH,0,w-1); f,e=read(j[0],j[-1]+1); f,e=f[:,j-j[0]],e[:,j-j[0]]; d=f-mid; edge=np.isfinite(d)&(e>.1); nb=np.isfinite(d)&(e<=.1)
    m=np.where(np.isfinite(d),d,0); W=np.where(edge,1,np.where(nb,.3,0)).astype("f4"); o=np.where(np.isfinite(d),d,np.nan)
    med=median_filter(np.where(np.isfinite(d),d,0),3); spike=np.isfinite(d)&(abs(d-med)>2)&nb; o[spike]=med[spike]
    for s in (1.5,4,12,30):
        q=gaussian_filter(W,s); v=gaussian_filter(m*W,s)/np.maximum(q,1e-6); t=np.isnan(o)&(q>.02); o[t]=v[t]
    o=np.where(np.isnan(o),0,o); n=normals(x*2); n=np.where(np.isfinite(n),n,0); y=x+SG*o[...,None]*n/2; K=np.where(~ok,0,np.where(edge,1,np.where(nb,2,3))).astype("u1"); i=slice(a-lo,b-lo); u=slice(r0-p0,r1-p0); x,y,o,K,ok=x[u],y[u],o[u],K[u],ok[u]
    if "ONLY" in os.environ: x[K==3]=y[K==3]=np.nan   # (a trial with faces for a part of the strip: the rest is left out)
    Y=np.memmap(OUT+".xyz.f4","f4","r+",shape=(hh,w,3)); Y[:,a:b]=y[:,i]; D=np.memmap(OUT+".d.i1","i1","r+",shape=(hh,w)); D[:,a:b]=np.where(ok,np.rint(SG*o*8).clip(-127,127),0)[:,i]; Q=np.memmap(OUT+".k.u8","u1","r+",shape=(hh,w)); Q[:,a:b]=K[:,i]
    if hh<h: Z=np.memmap(OUT+".0.xyz.f4","f4","r+",shape=(hh,w,3)); Z[:,a:b]=x[:,i]
    return np.bincount(K[:,i].ravel(),minlength=4),np.histogram(abs(o[:,i][ok[:,i]]),[0,.5,1,2,3,4,6,8,99])[0]
if __name__=="__main__":
    mid=float(os.environ["MID"]) if "MID" in os.environ else middle(); [np.memmap(OUT+e,d,"w+",shape=q) for e,d,q in ((".xyz.f4","f4",(hh,w,3)),(".d.i1","i1",(hh,w)),(".k.u8","u1",(hh,w)))+(((".0.xyz.f4","f4",(hh,w,3)),) if hh<h else ())]
    with ProcessPoolExecutor(int(os.environ.get("NP","6"))) as e: r=list(e.map(part,[(a,mid) for a in range(0,w,ST)]))
    c=sum(x[0] for x in r); g=sum(x[1] for x in r); 
    for o in (OUT,OUT+".0") if hh<h else (OUT,): open(o+".txt","w").write(f"{hh} {w} 0 0 4.0\n"); np.asarray(np.memmap("s.g.u8","u1","r",shape=(h,w))[r0:r1]).tofile(o+".g.u8")
    print("middle %.2f"%mid,"own edge, by neighbours, bridged",np.round(c[1:]/c[1:].sum(),4),"moved by <.5 1 2 3 4 6 8 more",np.round(g/g.sum(),4))
