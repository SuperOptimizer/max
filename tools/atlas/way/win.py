"""win.py: windows of a strip's ink maps. Strip(N): .get(c0,c1,r0,r1,side) -> mean of V3, V4, Studio (0..1, nan not read), in pixels of 9.362 um as the strip is stored; .cover(step): which pixels are read, on a grid of STEP pixels"""
import os; HOME=os.path.expanduser("~").replace(chr(92),"/")
import glob,json,os,numpy as np,pyarrow.parquet as pq
os.chdir(HOME+"/inkgen/atlas")
class Strip:
    def __init__(s,N,D=None):
        s.D=D or f"strips/{N}/maps"; s.um=json.load(open(next(f for f in (f"new/{N}/d/strip.json",f"new/{N[:4]}/d/strip.json") if os.path.exists(f))))["um"]; s.f=8*s.um/9.362; s.P=[]
        for p in sorted(glob.glob(s.D+"/*.parquet")):
            t=pq.read_table(p,columns=["top","left","width","height","grade"]).to_pydict(); s.P+=[(p,i,*v) for i,v in enumerate(zip(t["top"],t["left"],t["width"],t["height"],t["grade"]))]
        s.B=np.array([q[2:6] for q in s.P]).reshape(-1,4); s.c={}; s.n={}
    def rows(s,p,cols):
        if (p,tuple(cols)) not in s.c:
            if len(s.c)>6: s.c.pop(next(iter(s.c)))
            s.c[p,tuple(cols)]=pq.read_table(p,columns=cols)
        return s.c[p,tuple(cols)]
    def get(s,c0,c1,r0,r1,side="core",nets=("v3","v4","st")):
        x0,x1,y0,y1=(int(round(v*s.f)) for v in (c0,c1,r0,r1)); return s.px(x0,x1,y0,y1,side,nets)
    def px(s,x0,x1,y0,y1,side="core",nets=("v3","v4","st")):
        V=np.full((y1-y0,x1-x0),np.nan,"f4"); T,L,W,H=s.B.T; K=[f"{n}_{side}" for n in nets]
        for j in np.flatnonzero((L<x1)&(L+W>x0)&(T<y1)&(T+H>y0)):
            p,i,t,l,w,h,_=s.P[j]
            if p not in s.n: s.n[p]=set(pq.read_schema(p).names)
            if not set(K)<=s.n[p]: continue   # (read on one side only)
            tb=s.rows(p,K); a=sum(np.frombuffer(tb.column(k)[i].as_buffer(),"u1").reshape(h,w).astype("f4") for k in K)/len(K); a=np.where(a>0,(a-1)/254,np.nan); y,x=t-y0,l-x0; ya,xa,yb,xb=max(0,y),max(0,x),min(y1-y0,y+h),min(x1-x0,x+w); V[ya:yb,xa:xb]=a[ya-y:yb-y,xa-x:xb-x]
        return V
