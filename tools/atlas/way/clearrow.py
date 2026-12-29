"""clearrow.py ID LEFTCM RIGHTCM SCALE OUT [N]: clear.py for small letters, and with the lines' step.
Strokes as in clear.py, every length and width times SCALE (the letters' size against clear.py's); windows of 20 x 22 mm, one every 5 mm.
Two lists: A by strokes on clean ground as in clear.py; B by rows: how well the strokes' heights fall on lines of one step, z = |sum l e^(2 pi i y / step)|^2 / sum l^2,
the best over the steps of a range and five slopes. The same z at steps where no lines are expected is the control: STEPS=3.6-3.9,3.0-3.3,5.0-5.3 (first: the one looked for).
Writes OUT.npz (strokes, windows)."""
import os,sys; sys.path[:0]=["strips"]; import numpy as np; from win import *; from scipy import ndimage as ndi; from concurrent.futures import ProcessPoolExecutor
px=9.362e-3*2; THR,PEAK=float(os.environ.get("THR",".6")),float(os.environ.get("PEAK",".75"))
def part(a):
    N,x0,x1,k_=a; s=Strip(N); H=int(json.load(open(f"new/{N}/d/strip.json"))["h"]*s.f)//2*2; h=lambda z: z[:H,:(x1-x0)//2*2].reshape(H//2,2,-1,2).mean((1,3)); v,w,t=(h(s.px(x0,x1,0,H,os.environ.get("SIDE","core"),(n,))) for n in ("v3","v4","st")); m=(v+w+t)/3; k=np.isfinite(m); m=np.nan_to_num(m); lo=np.nan_to_num(np.minimum(v,w)); L,n=ndi.label(m>THR); S=[]; ink=np.zeros(m.shape,bool)
    for i,o in enumerate(ndi.find_objects(L),1):
        b=L[o]==i; A=b.sum()*px*px
        if A<.2*k_*k_ or A>4*k_*k_ or lo[o][b].max()<PEAK: continue
        y,x=np.nonzero(b); l=np.hypot(np.ptp(y),np.ptp(x))*px
        if not k_<=l<=5*k_: continue
        d=ndi.distance_transform_edt(np.pad(b,1))[1:-1,1:-1]; wd=2*d.max()*px
        if wd>.95*k_ or wd<.15*k_: continue
        S.append((o[0].start+y.mean(),o[1].start+x.mean(),A/max(np.mean(d[b])*4*px,1e-3))); ink[o]|=b
    dirt=ndi.binary_erosion(m>min(.45,THR),iterations=2)&~ndi.binary_dilation(ink,iterations=6); return x0,np.array(S).reshape(-1,3),ndi.zoom(k.astype("f4"),1/8,order=1),dirt[::8,::8]
def z(y,x,l,a,b): return max(abs((l*np.exp(2j*np.pi*(y+sl*x)/t)).sum())**2/(l*l).sum() for t in np.arange(a,b+.01,.1) for sl in (-.04,-.02,0,.02,.04))
if __name__=="__main__":
    N,cl,cr,k_,out=sys.argv[1],*map(float,sys.argv[2:5]),sys.argv[5]; top=int(sys.argv[6]) if len(sys.argv)>6 else 18; G=[tuple(map(float,s.split("-"))) for s in os.environ.get("STEPS","3.6-3.9,3.0-3.3,5.0-5.3").split(",")]
    J=json.load(open(f"new/{N}/d/strip.json")); f=8*J["um"]/9.362; st=4000; X0=int(cl/9.362e-4)//st*st; X1=min(int(J["w"]*f),int(cr/9.362e-4))
    with ProcessPoolExecutor(3) as e: R=list(e.map(part,[(N,x,min(X1,x+st),k_) for x in range(X0,X1-400,st)]))
    P=np.concatenate([np.c_[s[:,0],s[:,1]+(x-X0)/2,s[:,2]] for x,s,*_ in R if len(s)]); n=int(np.ceil(st/16)); K=np.concatenate([r[2][:,:n] for r in R],1); D=np.concatenate([r[3][:K.shape[0],:n] for r in R],1); q=8*px; hy,hx=22/q,20/q; g=5/q; O=[]
    I=lambda z: np.pad(z.astype("f8").cumsum(0).cumsum(1),((1,0),(1,0))); c=lambda T,a,b,d,e:(T[b,e]-T[a,e]-T[b,d]+T[a,d]); IK,ID=I(K>.5),I(D[:K.shape[0],:K.shape[1]])
    for y in np.arange(0,K.shape[0]-hy+1,g):
        for x in np.arange(0,K.shape[1]-hx,g):
            a,b,d,e=int(y),int(y+hy),int(x),int(x+hx); r=c(IK,a,b,d,e)*q*q/100
            if r<2.2: continue
            m=(P[:,0]>=y*8)&(P[:,0]<(y+hy)*8)&(P[:,1]>=x*8)&(P[:,1]<(x+hx)*8); p=P[m]; Z=[z(p[:,0]*px,(p[:,1]-(x+hx/2)*8)*px,p[:,2],*w) if len(p)>=8 else np.nan for w in G]
            O.append((p[:,2].sum()/r*(1-c(ID,a,b,d,e)*q*q/100/r)**4,(X0+(x+hx/2)*16)*9.362e-4,(y+hy/2)*16/f,len(p),r,*Z))
    O=np.array(O); np.savez(out,windows=O,strokes=P,x0=X0)
    def best(key,ok):
        B=[]
        for o in O[ok][np.argsort(-O[ok][:,key],kind="stable")]:
            if all(abs(o[1]-p[1])>2 or abs(o[2]-p[2])*8*J["um"]*1e-4>1.5 for p in B): B.append(o)
            if len(B)>=top: break
        return B
    w=O[:,3]>=8; print(N,len(O),"windows,",int(w.sum()),"with 8 strokes or more; score 50/90/99/99.9 %:",np.percentile(O[:,0],[50,90,99,99.9]).round(1)); al=np.ones(len(O),bool)
    for t in (4,6,8,10,12): print("  rows z over %d:"%t," ".join("%.1f-%.1f mm %d"%(*G[i],(O[w,5+i]>t).sum()) for i in range(len(G))))
    for name,key,ok in (("A: strokes",0,al),("B: rows",5,w)):
        print(name)
        for i,o in enumerate(best(key,ok)): print("%2d at %.1f cm row %d: score %.1f, %d strokes, %.1f cm2, z %s"%(i+1,o[1],o[2],o[0],o[3],o[4]," ".join("%.1f"%v for v in o[5:])))
