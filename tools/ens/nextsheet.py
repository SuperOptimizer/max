"""nextsheet.py LIST OUT.txt SETS N: does the ink label fit the sheet it lies on better than the sheets next door? At labelled points of a window of 200 voxels of 8 to 9.4 um: the grey along the label's own normal from -48 to +48 voxels; the label's face (air before it, papyrus behind) and the nearest face of the same sense
between 9 and 46 voxels on either side (a fall of 15 levels and more). Grey of the outermost four voxels of each; ink less blank with the same marks on all three sheets, window by window. A label on the right sheet: own over both neighbours; one laid a sheet off: a neighbour over its own"""
import sys,os,re,subprocess,tempfile,numpy as np; from scipy import ndimage as nd; from concurrent.futures import ProcessPoolExecutor; sys.path[:0]=["/root/r0211","/root/arm"]; from turnjudge_sample import sample; import onpap2 as O
D=np.arange(-48,49)
def one(j):
    k,l=j; r=np.random.default_rng(k[1]); um=float(l[6]); q=1 if um>5 else 4; H=96; c=np.array([float(v)+float(l[3])/2 for v in l[:3]]); o=np.round(c).astype(int)-H*q; f=tempfile.mktemp(dir="/dev/shm")
    p=subprocess.run(["/root/maxg/out/box",l[4],*map(str,o),*[str(2*H*q)]*3,f],env=dict(os.environ,BOX_HOLES="1"),capture_output=True)
    if p.returncode or not os.path.exists(f): return k,None
    G=np.fromfile(f,np.uint8).reshape((2*H*q,)*3); os.remove(f)
    if q>1: G=G.reshape(2*H,q,2*H,q,2*H,q).mean((1,3,5))
    G=G.astype("f4"); I=slice(40,2*H-40); n0=2*H-80; g=np.arange(40,2*H-40); X=np.stack(np.meshgrid(g,g,g,indexing="ij"),-1).reshape(-1,3); M=np.array(l[8:20],float).reshape(3,4); L=sample(l[7],(o+(X+.5)*q-.5)@M[:,:3].T+M[:,3])[0].reshape((n0,)*3); L=np.where(L==2,0,L); Y=np.argwhere(L>0); lab=L[L>0]; a=lab>127; b=lab<=64
    if a.sum()<150 or b.sum()<150: return k,None
    pick=np.r_[r.permutation(np.flatnonzero(a))[:2500],r.permutation(np.flatnonzero(b))[:2500]]; Y=Y[pick]; a=a[pick]; T=np.zeros((len(Y),3,3)); B=(L>0).astype("f4")
    for u in range(3):
        for v in range(u,3): od=[0,0,0]; od[u]+=1; od[v]+=1; T[:,u,v]=T[:,v,u]=nd.gaussian_filter(B,2.5,order=od,truncate=3)[tuple(Y.T)]
    e,v=np.linalg.eigh(T); n=v[:,:,0]; N=np.linalg.eigh(n.T@n)[1][:,2]; n*=np.where(n@N<0,-1,1)[:,None]; P=np.stack([nd.map_coordinates(G,(Y+40+d*n).T,order=1,mode="constant",cval=np.nan) for d in D],1)
    if np.nanmean(P[:,51:57])<np.nanmean(P[:,40:46]): P=P[:,::-1]
    S=nd.uniform_filter1d(np.nan_to_num(P),3,axis=1); fall=np.full(P.shape,-1e3,"f4"); fall[:,3:-3]=S[:,5:-1]-S[:,1:-5]; fall[~np.isfinite(P)]=-1e3; i=np.arange(len(P)); out=[]
    top=lambda j: np.nanmean(np.stack([P[i,np.clip(j+t,0,96)] for t in (0,1,2,3)]),0)
    own=48-5+fall[:,43:54].argmax(1); ok=fall[i,own]>15; g0=top(own); res=[]
    for lo,hi in ((2,40),(57,95)):
        j=lo+fall[:,lo:hi].argmax(1); good=ok&(fall[i,j]>15); gj=top(j); m=good&np.isfinite(gj)&np.isfinite(g0)
        res.append((g0[m&a].mean()-g0[m&~a].mean(),gj[m&a].mean()-gj[m&~a].mean()) if (m&a).sum()>=40 and (m&~a).sum()>=40 else (np.nan,np.nan))
    m=ok&np.isfinite(g0); return k,(g0[m&a].mean()-g0[m&~a].mean() if (m&a).sum()>=40 and (m&~a).sum()>=40 else np.nan,res[0][0],res[0][1],res[1][0],res[1][1])
if __name__=="__main__":
    W=re.compile(sys.argv[3]); N=int(sys.argv[4]); S={}
    for l in open(sys.argv[1]):
        t=l.split()
        if len(t)==20 and W.search(O.name(t)): S.setdefault((O.name(t),t[4].split("/")[-2][:14] if "scans" in t[4] else "frag"),[]).append(t)
    r=np.random.default_rng(29); J=[((s,i),v[a]) for s,v in S.items() for i,a in enumerate(r.permutation(len(v))[:N])]; J=[((k[0],1000*a+k[1]),l) for a,(k,l) in enumerate(J)]; R={}
    with ProcessPoolExecutor(int(os.environ.get("JOBS","10"))) as e:
        for k,x in e.map(one,J,chunksize=1):
            if x is not None: R.setdefault(k[0],[]).append(x)
    w=open(sys.argv[2],"w"); print("ink less blank, grey levels, +- error over windows; share: windows where the own sheet is over the neighbour\n%-24s %-14s %5s  own sheet   | own, sheet before it, share | own, sheet behind it, share"%("set","scan","win"),file=w)
    st=lambda v: (np.nanmean(v),np.nanstd(v)/max(np.isfinite(v).sum()-1,1)**.5)
    for s,v in sorted(R.items()):
        v=np.array(v); a=[st(v[:,i]) for i in range(5)]; sh=[np.nanmean(np.where(np.isfinite(v[:,2*i+1]),v[:,2*i+1]>v[:,2*i+2],np.nan)) for i in (0,1)]; print("%-24s %-14s %5d %+5.1f +- %.1f | %+5.1f, %+5.1f +- %.1f, %.2f (%d) | %+5.1f, %+5.1f +- %.1f, %.2f (%d)"%(s[0][:24],s[1],np.isfinite(v[:,0]).sum(),*a[0],a[1][0],*a[2],sh[0],np.isfinite(v[:,1]).sum(),a[3][0],*a[4],sh[1],np.isfinite(v[:,3]).sum()),file=w,flush=True)
    print("NEXTDONE",file=w)
