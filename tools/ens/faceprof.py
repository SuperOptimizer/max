"""faceprof.py TWO.npz NAME.ok OUT.npz: how deep in the sheet does the ink of a dense label volume lie, seen from each of its two faces? TWO: twopts.py's points of both faces of PHerc1667's turns (the recto of turn k, over the gap the verso of turn k+1). Only where the gap is 6 to 40 voxels wide (58 to 384 um), so that the faces cannot be mixed up
From every point a straight line into its own sheet, the direction that of the gap there (from the nearest point of the other face to this one), T = -6 .. 30 voxels of 9.6 um: share of ink (over half), blank papyrus, air, unknown at each depth. Ink that is laid right stands at 0 to 4 under the recto and nowhere under the verso until the sheet's other side; ink on the verso at 0 to 4 with nothing between it and the sheet's own recto is ink on the back
Chance: the same lines from points moved 10 to 14 voxels to either side are in the profile itself. OUT: a point each, place, turn, face, gap, ink within -1..4, papyrus known within 0..4 (both for places.py)"""
import os,sys,subprocess,shutil,numpy as np
sys.path.insert(0,"/root/arm"); import feed; from concurrent.futures import ThreadPoolExecutor; from scipy.spatial import cKDTree
Z=np.load(sys.argv[1]); z,u=open(sys.argv[2]).read().split()[:2]; u=u.rstrip("/"); u=u if u.endswith("/0") else u+"/0" if u.endswith(".zarr") else u+"/"+z+"/0"; loc="/root/chkfp/0"; a=feed.Arr(loc,u); EX=ThreadPoolExecutor(48)
r,v=Z["recto"].astype("f4"),Z["verso"].astype("f4"); P=[]; N=[]; W=[]; F=[]; G=[]
for f,(p,o,g,w) in enumerate(((r,v,Z["dr"],Z["wr"]),(v,r,Z["dv"],Z["wv"]))): k=(g>=6)&(g<40); d,i=cKDTree(o).query(p[k],workers=32); n=(p[k]-o[i])/d[:,None]; P.append(p[k]); N.append(n); W.append(w[k]); F.append(np.full(k.sum(),f)); G.append(d)
P,N,W,F,G=map(np.concatenate,(P,N,W,F,G)); T=np.arange(-6,31); C=np.zeros((len(P),len(T)),"u1"); S=P[:,0].astype(int)//128
def slab(s):
    m=np.flatnonzero(S==s)
    if not len(m): return
    lo=np.maximum(np.floor(P[m].min(0)).astype(int)-32,0); hi=np.minimum(np.ceil(P[m].max(0)).astype(int)+33,a.shape); n=hi-lo; f=f"/root/chkfp/{s}.raw"; g=[range(max(int(lo[i])-32,0)//128,(min(int(hi[i])+32,int(a.shape[i]))-1)//128+1) for i in range(3)]; list(EX.map(lambda c: a.fetch([c]),[(i,j,k) for i in g[0] for j in g[1] for k in g[2]]))
    q=subprocess.run(["/root/maxx/out/box",loc,*map(str,lo),*map(str,n),f],capture_output=True,text=True); assert not q.returncode,q.stderr
    w=np.memmap(f,"u1","r",shape=tuple(int(x) for x in n)); L=np.array([0,1,2]+[3]*125+[4]*128,"u1")   # 0 unknown, 1 blank, 2 air, 3 under half, 4 ink
    for j,t in enumerate(T): e=np.rint(P[m]+t*N[m]).astype(int)-lo; ok=((e>=0)&(e<n)).all(1); C[m[ok],j]=L[w[tuple(e[ok].T)]]
    del w; os.remove(f)
R=sorted(set(S.tolist())); [slab(s) for s in R]; ink=C==4; pap=(C==1)|(C>=3)
for f,x in enumerate(("recto","verso")):
    k=(F==f)&(pap[:,6:11].sum(1)>=3); print("FACEPROF %s: %d points over a gap of 58 to 384 um, %d with papyrus known at 0 to 4 voxels under the face. Of these, at each depth T in voxels: ink / papyrus / air / unknown, %%"%(x,(F==f).sum(),k.sum()))
    for j in range(0,len(T),2): print("   T %3d  %5.2f  %5.1f  %5.1f  %5.1f"%(T[j],100*ink[k,j].mean(),100*pap[k,j].mean(),100*(C[k,j]==2).mean(),100*(C[k,j]==0).mean()))
# the sheet's own thickness along the line: from the first papyrus at T -1 .. 3 to the first voxel after it that is none; ink on the outermost voxel, the second, .. from the face looked from, and from the far face
q=pap[:,5:10]; first=np.where(q.any(1),5+q.argmax(1),0); X=np.concatenate([pap,np.zeros((len(pap),1),bool)],1); run=np.array([0]*len(X)); live=first>0
for j in range(40): i=np.minimum(first+j,X.shape[1]-1); live&=X[np.arange(len(X)),i]; run+=live
hit=lambda k,d: ink[np.flatnonzero(k),np.minimum(first[k]+d,ink.shape[1]-1)]
for f,x in enumerate(("recto","verso")):
    print("THICK %s: thickness of the sheet in the volume, voxels, quantiles 10 25 50 75 90: %s"%(x,np.percentile(run[(F==f)&(run>0)],[10,25,50,75,90])))
    for lo_,hi_ in ((1,4),(4,6),(6,8),(8,10),(10,13),(13,18),(18,40)):
        k=(F==f)&(run>=lo_)&(run<hi_)
        if k.sum()>500: print("   %2d to %2d voxels, %7d points: ink on the 1st to 8th voxel from this face, %%: "%(lo_,hi_-1,k.sum())+" ".join("%5.2f"%(100*hit(k,d).mean()) for d in range(min(8,hi_-1)))+" ; any in the sheet %.2f"%(100*np.mean([ink[i,first[i]:first[i]+run[i]].any() for i in np.flatnonzero(k)[::7]])))
front=ink[:,5:11].any(1); np.savez_compressed(sys.argv[3],P=P.astype("u2"),N=(N*100).astype("i1"),turn=W,face=F.astype("u1"),gap=G.astype("f2"),ink=front,deep=ink[:,13:26].any(1),known=pap[:,6:11].sum(1)>=3,thick=run.astype('u1'),out1=ink[np.arange(len(ink)),first]&(first>0),out3=ink[np.arange(len(ink)),np.minimum(first+2,36)]&(first>0)); shutil.rmtree("/root/chkfp")
