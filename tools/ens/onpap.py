"""onpap.py LIST OUT.npz [N windows a set (24)]: do the labels of a training list lie on the papyrus they speak of? Windows of 120 voxels of 8 to 9.4 um round crops by lot (2.4 um scans brought down four times). At up to 3,000 labelled voxels a window the way across the label's own sheet
(Hessian of the smoothed label: nothing of the scan is in it) and the grey along it from -8 to +8 voxels. Per window: the voxel d* at which the mean grey is highest; a label that follows a sheet has it near 0, one that runs through papyrus and air alike anywhere (within 3 of 0: .41 by chance).
The first rule (share on papyrus over chance) fell: PHerc0211's strip, which lies on the papyrus by eye, got +.05 with it, since .65 of a tight scroll is papyrus. New rule, written 27 December, 19:58 UTC, before any set but the three judges and 0211's strip was measured:
BAD: d* within 3 voxels in under .60 of the windows. DOUBTFUL: under .75. 'off': the median of |d*|. Papyrus: grey over Otsu's cut of the set"""
import sys,os,re,subprocess,tempfile,numpy as np; from scipy import ndimage as nd; from concurrent.futures import ProcessPoolExecutor; sys.path.insert(0,"/root/r0211"); from turnjudge_sample import sample
D=np.arange(-8,9)
def name(l): n=os.path.basename(l[7])[:-5]; return re.sub(r"-z\d+-y\d+-x\d+","-boxes",n)
def one(j):
    k,l=j; r=np.random.default_rng(k[1]); um=float(l[6]); q=1 if um>5 else 4; H=60; c=np.array([float(v)+float(l[3])/2 for v in l[:3]]); o=np.round(c).astype(int)-H*q; f=tempfile.mktemp(dir="/dev/shm")
    p=subprocess.run(["/root/maxg/out/box",l[4],*map(str,o),*[str(2*H*q)]*3,f],env=dict(os.environ,BOX_HOLES="1"),capture_output=True)
    if p.returncode or not os.path.exists(f): return k,None
    G=np.fromfile(f,np.uint8).reshape((2*H*q,)*3); os.remove(f)
    if q>1: G=G.reshape(2*H,q,2*H,q,2*H,q).mean((1,3,5))
    G=G.astype("f4"); g=np.arange(2*H); X=np.stack(np.meshgrid(g,g,g,indexing="ij"),-1).reshape(-1,3); M=np.array(l[8:20],float).reshape(3,4); L=sample(l[7],(o+(X+.5)*q-.5)@M[:,:3].T+M[:,3])[0].reshape((2*H,)*3); L=np.where(L==2,0,L)   # (2: blank by place, off the face)
    V=np.zeros(L.shape,bool); V[9:-9,9:-9,9:-9]=1; Y=np.argwhere((L>0)&V)
    if len(Y)<200: return k,None
    Y=Y[r.permutation(len(Y))[:3000]]; T=np.zeros((len(Y),3,3)); B=(L>0).astype("f4")
    for a in range(3):
        for b in range(a,3): od=[0,0,0]; od[a]+=1; od[b]+=1; T[:,a,b]=T[:,b,a]=nd.gaussian_filter(B,2.5,order=od,truncate=3)[tuple(Y.T)]
    e,v=np.linalg.eigh(T); n=v[:,:,0]; N=np.linalg.eigh(n.T@n)[1][:,2]; n*=np.where(n@N<0,-1,1)[:,None]; P=np.stack([nd.map_coordinates(G,(Y+d*n).T,order=1,mode="nearest") for d in D],1); lab=L[tuple(Y.T)]
    if P[:,11:].mean()<P[:,:6].mean(): P=P[:,::-1]
    return k,(P.astype("u1"),lab.astype("u1"),np.bincount(G[G>0].astype(int),minlength=256)[:256])
def otsu(h): p=h/h.sum(); w=np.cumsum(p); m=np.cumsum(p*np.arange(256)); s=(m[-1]*w-m)**2/np.maximum(w*(1-w),1e-9); return int(s.argmax())
if __name__=="__main__":
    S={}; N=int(sys.argv[3]) if len(sys.argv)>3 else 24
    for l in open(sys.argv[1]):
        t=l.split()
        if len(t)==20: S.setdefault((name(t),re.sub(r"-masked.*","",t[4].split("/")[-2])[:30] if "scans" in t[4] else t[4].split("/")[-3]),[]).append(t)
    tot=sum(map(len,S.values())); r=np.random.default_rng(9); J=[((s,i),v[a]) for s,v in S.items() for i,a in enumerate(r.permutation(len(v))[:N])]; J=[((k[0],1000*a+k[1]),l) for a,(k,l) in enumerate(J)]; print(len(S),"sets",len(J),"windows",flush=True); R={}
    with ProcessPoolExecutor(int(os.environ.get("JOBS","10"))) as e:
        for i,(k,x) in enumerate(e.map(one,J,chunksize=1)):
            if x: R.setdefault(k[0],[]).append(x)
            if i%100==99: print(i+1,"read",file=sys.stderr,flush=True)
    rows=[]; keep={}
    for s,x in R.items():
        h=sum(a[2] for a in x); t=otsu(h); g=np.arange(256); air=(h[:t]*g[:t]).sum()/max(h[:t].sum(),1); pap=(h[t:]*g[t:]).sum()/max(h[t:].sum(),1); W=np.stack([a[0].mean(0) for a in x]); W3=nd.uniform_filter1d(W,3,axis=1,mode="nearest"); d=np.abs(D[W3.argmax(1)]); lab=np.concatenate([a[1] for a in x]); on=np.concatenate([a[0][:,8] for a in x])>=t; ink=lab>127; bl=lab<=64
        A=lambda y: on[y].mean() if y.any() else np.nan; sh=(d<=3).mean(); pr=(W.mean(0)-air)/(pap-air); rows.append((sh,s,len(S[s])/tot,len(x),on.mean(),A(ink),A(bl),h[t:].sum()/h.sum(),np.median(d),pr,"BAD" if sh<.6 else "doubtful" if sh<.75 else "")); keep["|".join(s)]=np.c_[W,d]
    np.savez_compressed(sys.argv[2],**keep); print("%-34s %-30s crops  win | brightest layer within 3 voxels, off | on papyrus: all  ink  blank  whole window | grey across, 0 air 1 papyrus, at -8 -6 -4 -2 0 2 4 6 8"%("set","scan"))
    for sh,s,c,n,m,i,b,ch,md,pr,v in sorted(rows,key=lambda a:a[0]): print("%-34s %-30s %.3f %4d |        %.2f       %.0f |            %.2f %.2f %.2f   %.2f | %s  %s"%(s[0][:34],s[1],c,n,sh,md,m,i,b,ch," ".join("%.2f"%a for a in pr[::2]),v),flush=True)
