"""fitlist.py OUT.lst N SIDE HARD.glob LISTS..: crops of SIDE voxels of 2.4 um (512) laid on the most labelled face of windows of 1024^3 (LISTS), coarse scans only: N/2 from hand labels, N/2 from the teachers' stretched mean, spread over the papyri, none twice from one window.
eighth(l, side): the best place in one window: (known cells of a face, ink over .5 in them, the block's line). The place moves by 8 cells of 9.6 um, the crop stays inside the window, so its chunks are at hand"""
import sys,os,glob,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=["/root/ph2","/root/maxf/tools"]
from handens import look
def cube(a,m):   # the sum over cubes of m cells, by integral volumes, at every place that is a multiple of 8
    c=np.zeros([x+1 for x in a.shape]); c[1:,1:,1:]=a.cumsum(0).cumsum(1).cumsum(2); i=np.arange(0,a.shape[0]-m+1,4); g=lambda x,y,z: c[np.ix_(x,y,z)]; j=i+m
    return g(j,j,j)-g(i,j,j)-g(j,i,j)-g(j,j,i)+g(i,i,j)+g(i,j,i)+g(j,i,i)-g(i,i,i)
def eighth(l,side=512,n=1,stretch=0.):
    t=l.split(); d=int(t[3]); um=float(t[6]); s=d-64; e=2.4/um; e=1. if abs(e-1)<2e-3 else e; c=.5*(s-1)+.5+e*(8*np.arange(128)+2-512); at=np.array(t[:3],int)+32
    x=look(t[7],np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+at,np.array(t[8:20],float).reshape(3,4)).reshape(128,128,128); m=side//8; k=((x>0)&(x!=2)); K=cube(k.astype(float),m); I=cube((x>127).astype(float),m); out=[]
    need=int(np.ceil(side*e*np.exp(stretch)+8+15)//16*16)+64
    for _ in range(n):
        i=np.unravel_index(np.argmax(K),K.shape)
        if K[i]<=0: break
        mid=np.array([at[a]+c[0]+(c[1]-c[0])*(4*i[a]+m/2-.5) for a in range(3)]); lo=np.round((mid-need/2)/2).astype(int)*2; o=np.array(t[:3],int); lo=np.clip(lo,o,o+d-need); lo+=lo%2
        out.append((8*int(K[i]),8*int(I[i]),tuple(int(v) for v in i)," ".join([*map(str,lo),str(need),*t[4:]])))
        for a in np.ndindex(*K.shape):
            if all(abs(a[b]-i[b])*4<m for b in range(3)): K[a]=0
    return out
if __name__=="__main__":
    out,N,side=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); NW=int(os.environ.get('NW','16')); r=np.random.default_rng(7); G=collections.defaultdict(lambda: collections.defaultdict(list))
    for f in sys.argv[4:]:
        for l in open(f):
            t=l.split()
            if len(t)==20 and t[5]=="-" and float(t[6])>3.5:
                b=os.path.basename(t[7]); k="mean" if "/ens-" in t[7] else "hand" if not b.startswith("atlas") and "/p3/" not in t[7] else None
                if k: G[k][b].append(l)
    with ProcessPoolExecutor(14) as P,open(out,"w") as f:
        for k,V in G.items():
            C=[v[i] for v in V.values() for i in r.permutation(len(v))[:NW]]; R=[x[0] for x in P.map(eighth,C,[side]*len(C)) if x]; B=collections.defaultdict(list)
            for x in R:
                if x[1]>=400 and x[0]-x[1]>=400: B[x[3].split()[7]].append(x)
            [v.sort(key=lambda x:-x[0]) for v in B.values()]; o=[]; j=0
            while len(o)<N//2 and any(len(v)>j for v in B.values()): o+=[v[j] for v in B.values() if len(v)>j]; j+=1
            o=o[:N//2]; f.writelines(x[3]+"\n" for x in o); print(k,len(o),"crops of",len({x[3].split()[7] for x in o}),"label volumes; face cells a crop, median",int(np.median([x[0] for x in o])),"= %.3f cm2 at 3 cells deep"%(np.median([x[0] for x in o])*9.6e-4**2/3),"; ink over .5 %.2f"%(sum(x[1] for x in o)/sum(x[0] for x in o)),flush=True)
