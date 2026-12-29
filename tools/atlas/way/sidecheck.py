"""sidecheck.py ID UM [ID UM ..]: is the side "-n" the inner face? (1) geometry: share of the ground whose -n (n = d_row x d_col in x y z) points at the scroll's centre line; which way rows and turns run; (2) the papyrus itself, without any count or centre: on the inner face (recto) the fibres run along the strip, on the outer face across it. Fibre direction (structure tensor of the scan, 100 to 500 um) in layers on the -n half and on the +n half of the sheet at 120 places drawn by seed 7: strength of "along" (1: all along, -1: all across)"""
import sys,json,os,numpy as np; from scipy import ndimage as ndi; from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=[os.path.expanduser("~/max-wt/atlas/tools"),os.path.expanduser("~/max-wt/atlas/tools/atlas")]
def one(a):
    X,scan,um=a; from zr import read; d=np.nanmean(np.linalg.norm(np.diff(X,axis=1),axis=-1)); f=np.arange(0,40,1/8.)[:312]; yy,xx=np.meshgrid(f,f,indexing="ij"); P=np.stack([ndi.map_coordinates(X[...,k],[yy,xx],order=1) for k in range(3)],-1); S=np.stack([ndi.gaussian_filter(X[...,k],2,mode="nearest") for k in range(3)],-1); n=np.cross(np.gradient(S,axis=0)[...,::-1],np.gradient(S,axis=1)[...,::-1])[...,::-1]; n/=np.linalg.norm(n,axis=-1,keepdims=True); M=np.stack([ndi.map_coordinates(n[...,k],[yy,xx],order=1) for k in range(3)],-1)
    e=np.concatenate([(P+M*t).reshape(-1,3) for t in (-12,16)]); lo=np.floor(e.min(0)).astype(int)-1; hi=np.ceil(e.max(0)).astype(int)+2
    if np.prod((hi-lo).astype(float))>3e8: return None
    V=read(scan,*map(int,lo),*map(int,hi-lo)); o=[]
    for t in range(-10,15):
        I=ndi.map_coordinates(V,np.moveaxis(P+M*t-lo,-1,0),order=1,output="f4"); J=ndi.gaussian_filter(I,1.5)-ndi.gaussian_filter(I,12); gy,gx=ndi.sobel(J,0),ndi.sobel(J,1); o.append((I.mean(),((gy**2).mean()-(gx**2).mean())/((gy**2).mean()+(gx**2).mean()+1e-9)))
    return o
if __name__=="__main__":
    for i in sys.argv[1:]:
        J=json.load(open(f"new/{i}/d/strip.json")) if os.path.exists(f"new/{i}/d/strip.json") else json.load(open(f"strips/{i}/spec.json")); h,w=map(int,open(f"new/{i}/s.txt").read().split()[:2]); X=np.memmap(f"new/{i}/s.xyz.f4","f4","r",shape=(h,w,3)); g=np.memmap(f"new/{i}/s.g.u8","u1","r",shape=(h,w)); C=np.loadtxt(f"strips/{i}/centre.txt"); q=1; r=np.random.default_rng(7); L=[]; ang=[]
        while len(L)<120:
            a,b=r.integers(0,h-40),r.integers(0,w-40)
            if (np.array(g[a:a+40,b:b+40])==3).all(): L.append(np.array(X[a:a+40,b:b+40])*2.-.5)
        v=[]; tz=[]; tt=[]
        for x in L:
            du,dv=x[-1].mean(0)-x[0].mean(0),x[:,-1].mean(0)-x[:,0].mean(0); n=np.cross(du[::-1],dv[::-1])[::-1]; p=x.mean((0,1)); c=np.array([np.interp(p[0]*q,C[:,0],C[:,k]) for k in (1,2)])/q; s=c-p[1:]; v.append(-(n[1:]@s)/np.linalg.norm(n)/np.linalg.norm(s)); tz.append(du[0]>0); tt.append(np.sign(-s[0]*dv[2]+s[1]*dv[1]))   # (y, x) cross: turn's sense seen in the slice
        import ct; t=f"strips/{i}/sidect"; os.makedirs(t,exist_ok=True); u=ct.url(J["scan"]); _,c,_=ct.meta(u,t); K=set()
        for x in L: lo,hi=(np.floor(np.nanmin(x,(0,1))-18)//c).astype(int),(np.ceil(np.nanmax(x,(0,1))+18)//c).astype(int); (hi-lo).max()<5 and K.update((a,b,d) for a in range(lo[0],hi[0]+1) for b in range(lo[1],hi[1]+1) for d in range(lo[2],hi[2]+1))
        ct.get(u,t,np.array(sorted(K)))
        with ProcessPoolExecutor(6) as e: R=np.array([z for z in e.map(one,[(x,t,J["um"]) for x in L if (np.nanmax(x,(0,1))-np.nanmin(x,(0,1))).max()<3*c]) if z])
        
        print(i,"-n points at the centre on %.2f of the places (mean cosine %.2f); rows rise with z on %.2f; sense of the turns %+.2f"%(np.mean(np.array(v)>0),np.mean(v),np.mean(tz),np.mean(tt)),len(R),"places",flush=True); m=R.mean(0); print("   layer (+: +n):      "," ".join("%5d"%t for t in range(-10,15,2))); print("   scan's grey         "," ".join("%5.0f"%a for a in m[::2,0])); print("   along (+) across (-)"," ".join("%5.2f"%a for a in m[::2,1])); inn,out=R[:,11:14,1].mean(1),R[:,17:21,1].mean(1); print("   near the -n face more along than deeper in: %.2f of the places"%np.mean(inn>out),flush=True)
