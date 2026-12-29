"""strokes.py LIST OUT.npy: strokes2.py, quick: volume by volume, every chunk of a label volume read once and kept at a quarter (cells of 33 to 38 um, the strongest label in each). For every crop whether its label holds a mark of the form of a pen stroke: marks over .5 that hang together in a box of 5 mm round the crop;
stroke: 1.2 mm or longer, .2 to 1.6 mm wide, and not a straight thin line that crosses the box (4.6 mm or longer and over 8 times as long as wide: a fibre, a crack, a join).
A line per crop: known cells, ink cells, ink cells of strokes, ink cells of lines left out, all in the crop of 1.23 mm; mm2 of ink of strokes there (cells of the thickest of the three views)"""
import sys,os,json,numpy as np,numcodecs; from scipy import ndimage as nd; from concurrent.futures import ProcessPoolExecutor
Q=4
def vol(j):
    f,L=j; J=json.load(open(f+"/.zarray")); s=J.get("dimension_separator","."); z=numcodecs.get_codec(J["compressor"]); keep={}; out=[]
    def ch(k):
        if k not in keep:
            p=f+"/"+s.join(map(str,k)); keep[k]=np.frombuffer(z.decode(open(p,"rb").read()),"u1").reshape((32,4)*3).max((1,3,5)) if os.path.exists(p) else None
            if len(keep)>12000: keep.pop(next(iter(keep)))
        return keep[k]
    for i,l in L:
        um=float(l[6]); M=np.array(l[8:20],float).reshape(3,4); lq=um/abs(np.linalg.det(M[:,:3]))**(1/3)*Q/1000; n=int(5/lq)//2*2; c=(np.array([float(v)+float(l[3])/2 for v in l[:3]])@M[:,:3].T)+M[:,3]; o=np.round(c/Q).astype(int)-n//2; B=np.zeros((n,)*3,"u1"); a,b=o//32,(o+n-1)//32
        for k in np.ndindex(*(b-a+1)):
            q=tuple(int(v) for v in a+np.array(k))
            if min(q)<0: continue
            v=ch(q)
            if v is None: continue
            p=np.array(q)*32-o; x=np.maximum(p,0); y=np.minimum(p+32,n); B[x[0]:y[0],x[1]:y[1],x[2]:y[2]]=v[x[0]-p[0]:y[0]-p[0],x[1]-p[1]:y[1]-p[1],x[2]-p[2]:y[2]-p[2]]
        m=n//2; h=int(.615/lq); I=(slice(m-h,m+h),)*3; K=B>127; known=int((B[I]>0).sum())
        if not K[I].any(): out.append((i,known,0,0,0,0)); continue
        C,_=nd.label(K,np.ones((3,3,3))); W=C[I]; ids,cnt=np.unique(W[W>0],return_counts=True); ob=nd.find_objects(C); st=lin=0; S=np.zeros(W.shape,bool)
        for t,a_ in zip(ids,cnt):
            Y=np.argwhere(C[ob[t-1]]==t).astype("f4")*lq
            if len(Y)<25: continue
            Y=Y[::len(Y)//40000+1]; Y=Y-Y.mean(0); e,v=np.linalg.eigh(Y.T@Y/len(Y)); u=Y@v[:,2]; ln=np.percentile(u,99)-np.percentile(u,1); T=np.round(Y@v[:,1:]/(2*lq)).astype(int); g=np.round(Y@v[:,1:][:,::-1]/(2*lq)).astype(int); w=len(np.unique(np.round(u/(2*lq)).astype(int)*100000+np.round(Y@v[:,1]/(2*lq)).astype(int)))*(2*lq)**2/max(ln,1e-3)
            if ln>=1.2 and .2<=w<=1.6:
                if ln>=4.6 and ln>8*w: lin+=a_
                else: st+=a_; S|=W==t
        out.append((i,known,int((W>0).sum()),int(st),int(lin),max(int(S.any(x).sum()) for x in (0,1,2))*lq*lq))
    return out
if __name__=="__main__":
    J=[l.split() for l in open(sys.argv[1])]; V={}; R=np.zeros((len(J),5),"f8"); R[:,0]=-1
    for i,l in enumerate(J):
        if l[7]!="-": V.setdefault(l[7],[]).append((i,l))
    P=[]
    for f,L in V.items(): L.sort(key=lambda x: tuple(int(x[1][k])//512 for k in range(3))); P+=[(f,L[a:a+250]) for a in range(0,len(L),250)]
    P.sort(key=lambda x: -len(x[1]))
    with ProcessPoolExecutor(int(os.environ.get("JOBS","8"))) as e:
        for o in e.map(vol,P):
            for i,*x in o: R[i]=x
    np.save(sys.argv[2],R); print("STROKES",len(R),"crops; failed",int((R[:,0]<0).sum()),"with a stroke over .03 / .05 / .1 mm2",*[(R[:,4]>t).mean().round(3) for t in (.03,.05,.1)])
