"""clear.py ID [N]: the clearest places of a strip: windows of 20 x 15 mm, one every 5 mm. Strokes: blobs of the three nets' mean over .6 on half-size pixels (18.7 um), 1 to 5 mm long, .15 to .9 mm wide in the mean (area / length), that hold .75 somewhere in V3 and V4 both; score = strokes' length in mm per cm2 read x (1 - share of the window over .45 outside strokes)^4. Prints the best, no two within 2 cm"""
import os,sys; sys.path[:0]=["strips"]; import numpy as np; from win import *; from scipy import ndimage as ndi; from concurrent.futures import ProcessPoolExecutor
px=9.362e-3*2
def part(a):
    N,x0,x1=a; s=Strip(N); H=int(json.load(open(f"new/{N}/d/strip.json"))["h"]*s.f)//2*2; f=lambda n: s.px(x0,x1,0,H,os.environ.get("SIDE","core"),(n,)); h=lambda z: z[:H,:(x1-x0)//2*2].reshape(H//2,2,-1,2).mean((1,3)); v,w,t=(h(f(n)) for n in ("v3","v4","st")); m=(v+w+t)/3; k=np.isfinite(m); m=np.nan_to_num(m); lo=np.nan_to_num(np.minimum(v,w)); L,n=ndi.label(m>.6); S=[]
    ink=np.zeros(m.shape,bool)
    for i,o in enumerate(ndi.find_objects(L),1):
        b=L[o]==i; A=b.sum()*px*px
        if A<.2 or A>4 or lo[o][b].max()<.75: continue
        y,x=np.nonzero(b); l=np.hypot(np.ptp(y),np.ptp(x))*px
        if not 1<=l<=5: continue
        d=ndi.distance_transform_edt(np.pad(b,1))[1:-1,1:-1]; wd=2*d.max()*px
        if wd>.95 or wd<.15: continue
        ln=A/max(np.mean(d[b])*4*px,1e-3); S.append((o[0].start+y.mean(),o[1].start+x.mean(),ln)); ink[o]|=b
    dirt=ndi.binary_erosion(m>.45,iterations=2)&~ndi.binary_dilation(ink,iterations=6); return x0,np.array(S).reshape(-1,3),ndi.zoom(k.astype("f4"),1/8,order=1),dirt[::8,::8]
if __name__=="__main__":
    N=sys.argv[1]; top=int(sys.argv[2]) if len(sys.argv)>2 else 20; J=json.load(open(f"new/{N}/d/strip.json")); f=8*J["um"]/9.362; W=int(J["w"]*f); st=4000
    with ProcessPoolExecutor(3) as e: R=list(e.map(part,[(N,x,min(W,x+st)) for x in range(0,W-400,st)]))
    P=np.concatenate([np.c_[s[:,0],s[:,1]+x/2,s[:,2]] for x,s,*_ in R if len(s)]); K=np.concatenate([r[2][:,:int(np.ceil(st/16))] for r in R],1); D=np.concatenate([r[3][:K.shape[0],:int(np.ceil(st/16))] for r in R],1); q=8*px; hy,hx=15/q,20/q; g=5/q; O=[]
    I=lambda z: np.pad(z.astype("f8").cumsum(0).cumsum(1),((1,0),(1,0))); c=lambda T,a,b,d,e:(T[b,e]-T[a,e]-T[b,d]+T[a,d]); IK,ID=I(K>.5),I(D[:K.shape[0],:K.shape[1]])
    for y in np.arange(0,K.shape[0]-hy+1,g):
        for x in np.arange(0,K.shape[1]-hx,g):
            a,b,d,e=int(y),int(y+hy),int(x),int(x+hx); r=c(IK,a,b,d,e)*q*q/100
            if r<1.5: continue
            m=(P[:,0]>=y*8)&(P[:,0]<(y+hy)*8)&(P[:,1]>=x*8)&(P[:,1]<(x+hx)*8); O.append((P[m,2].sum()/r*(1-c(ID,a,b,d,e)*q*q/100/r)**4,(x+hx/2)*8*2*9.362e-4,(y+hy/2)*8*2/f,int(m.sum()),r))
    O.sort(reverse=True); B=[]
    for o in O:
        if all(abs(o[1]-p[1])>2 or abs(o[2]-p[2])*8*J["um"]*1e-4>1.5 for p in B): B.append(o)
        if len(B)>=top: break
    v=np.array([o[0] for o in O]); print(N,len(O),"windows; score 50/90/99/99.9 %:",np.percentile(v,[50,90,99,99.9]).round(1))
    for i,o in enumerate(B): print("%2d score %.1f at %.1f cm row %d: %d strokes, %.1f cm2"%(i+1,o[0],o[1],o[2],o[3],o[4]))
    np.save(f"strips/{N}/clear{os.environ.get(chr(83)+chr(73)+chr(68)+chr(69),str())}.npy",np.array(O))
