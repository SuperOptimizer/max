"""twoface.py TWO.npz NAME.ok: does the ink of a dense label volume stand on the right face of the sheet? TWO: points of both faces of PHerc1667's turns, drawn by the team (scrollprize/datasets, pherc1667-two-faced, MIT), brought to the volume's grid (level 2, 9.596 um): recto of turn k and, over the gap, verso of turn k+1, and for each point how far the nearest one of the other face lies
At every point the volume is read: the voxel itself, and whether ink (over half) lies within 1 and 2 voxels. Ink on the verso is an error of place (the label is laid on the wrong side of a gap) unless the two faces touch: so the figures come by the width of the gap. Points of unknown ground do not count
Then the ink itself, one voxel of four: that within 3 voxels of a drawn face, whether it lies nearer to the recto or to the verso, by the width of the gap there; and for ink on the verso over a gap of 6 voxels and more, whether the recto across the gap holds ink too"""
import os,sys,subprocess,shutil,numpy as np
sys.path.insert(0,"/root/arm"); import feed; from concurrent.futures import ThreadPoolExecutor; from scipy import ndimage as nd
Z=np.load(sys.argv[1]); z,u=open(sys.argv[2]).read().split()[:2]; u=u.rstrip("/"); u=u if u.endswith("/0") else u+"/0" if u.endswith(".zarr") else u+"/"+z+"/0"; loc="/root/chk2f/0"; a=feed.Arr(loc,u); EX=ThreadPoolExecutor(48)
P=np.concatenate([Z["recto"],Z["verso"]]).astype("i4"); F=np.repeat([0,1],[len(Z["recto"]),len(Z["verso"])]); G=np.concatenate([Z["dr"],Z["dv"]]).astype("f4"); W=np.concatenate([Z["wr"],Z["wv"]]); from scipy.spatial import cKDTree; TR=[cKDTree(P[F==f]) for f in (0,1)]; GF=[G[F==f] for f in (0,1)]; K=[]; T0=0; rg=np.random.default_rng(5); R=np.zeros((len(P),4),"u1"); ok=((P>=0)&(P<a.shape)).all(1)
for s in range(P[:,0].min()//128,P[:,0].max()//128+1):
    m=np.flatnonzero(ok&(P[:,0]//128==s))
    if not len(m): continue
    p=P[m]; lo=np.maximum(p.min(0)-3,0); hi=np.minimum(p.max(0)+4,a.shape); n=hi-lo; f="/root/chk2f/b.raw"
    g=[range(max(int(lo[i])-32,0)//128,(min(int(hi[i])+32,int(a.shape[i]))-1)//128+1) for i in range(3)];   # (the reader looks 31 voxels past a box)
    list(EX.map(lambda c: a.fetch([c]),[(i,j,k) for i in g[0] for j in g[1] for k in g[2]]))
    r=subprocess.run(["/root/maxx/out/box",loc,*map(str,lo),*map(str,n),f],capture_output=True,text=True); assert not r.returncode,r.stderr
    w=np.fromfile(f,"u1").reshape(n); e=tuple((p-lo).T); i=w>127; R[m,0]=w[e]
    for j,rad in ((1,1),(2,2)): R[m,j]=nd.maximum_filter(i,2*rad+1)[e]
    y=np.argwhere(i)+lo; y=y[(y[:,0]//128==s)&(rg.random(len(y))<.25)]; T0+=len(y)
    if len(y): (dr,ir),(dv,iv)=(t.query(y,distance_upper_bound=3.01,workers=24) for t in TR); h=np.minimum(dr,dv)<=3; v=(dv<dr)[h]; K.append(np.stack([v,np.where(v,GF[1][np.minimum(iv[h],len(GF[1])-1)],GF[0][np.minimum(ir[h],len(GF[0])-1)])],1))
    R[m,3]=nd.maximum_filter((w==1)|(w>2),3)[e]
kn=R[:,3]>0
for lbl,gm in (("all",G>=0),("gap under 3 voxels (29 um)",G<3),("3 to 6",(G>=3)&(G<6)),("6 to 12",(G>=6)&(G<12)),("12 to 25",(G>=12)&(G<25)),("over 25 (.24 mm)",G>=25)):
    t=[]
    for f in (0,1): k=kn&gm&(F==f); v=R[k]; t.append((int((gm&(F==f)).sum()),int(k.sum()),*(100*x.mean() if len(v) else 0 for x in (v[:,0]>127,v[:,1]>0,v[:,2]>0,(v[:,0]==1)|((v[:,0]>2)&(v[:,0]<128)),v[:,0]==2))))
    print("TWOFACE %-28s "%lbl+"; ".join("%s: %d points, %d on papyrus we know: ink there %.2f %%, within 1 voxel %.2f, within 2 %.2f, blank %.1f, air %.1f"%(x,*y) for x,y in zip(("recto","verso"),t)),flush=True)
K=np.concatenate(K); print(f"INKFACE {T0*4} ink voxels, {len(K)*4} within 3 voxels of a drawn face: nearer to the verso {100*K[:,0].mean():.1f} %; "+"; ".join(f"{n}: {100*K[g,0].mean():.1f} % of {g.sum()*4}" for n,g in (("gap under 3",K[:,1]<3),("3 to 6",(K[:,1]>=3)&(K[:,1]<6)),("6 to 12",(K[:,1]>=6)&(K[:,1]<12)),("12 and more",K[:,1]>=12))))
j=np.flatnonzero(kn&(F==1)&(G>=6)&(G<40)&(R[:,1]>0)); q=np.flatnonzero(F==0)[TR[0].query(P[j],workers=24)[1]]; print("ink on the verso over a gap of 6 to 40 voxels: %d points; the recto across it: ink too %.1f %%, blank or air beside papyrus %.1f, unknown %.1f"%(len(j),*(100*x.mean() for x in (R[q,1]>0,(R[q,1]==0)&kn[q],~kn[q]))))
for w in np.unique(W): k=[kn&(W==w)&(F==f)&(G>=6) for f in (0,1)]; print("turn %3d: "%w+", ".join("%s %7d known, ink within 1 voxel %5.2f %%"%(x,j.sum(),100*(R[j,1]>0).mean() if j.any() else 0) for x,j in zip(("recto","verso"),k)))
shutil.rmtree("/root/chk2f")
