"""scribdense.py STOS.parquet NAME.ok SCROLL [OUT.npz]: what a dense label volume says where a person drew a line in the scan (scrollprize/datasets, stos/, MIT; the hand-drawn ones only), for a scroll whose volume lies on level 2 of the very scan (PHerc1667): shares of the lines' points, by kind: ink within 1 voxel (9.6 um), else blank papyrus, else air, else unknown. The lines were not used to make the volume, so this is a check by hand of ink, blank and face together. Each line counts as one: the error is over lines. OUT: a line's middle, kind and shares"""
import os,sys,subprocess,shutil,numpy as np,pyarrow.parquet as pq
sys.path.insert(0,"/root/arm"); import feed; from concurrent.futures import ThreadPoolExecutor
z,u=open(sys.argv[2]).read().split()[:2]; u=u.rstrip("/"); u=u if u.endswith("/0") else u+"/0" if u.endswith(".zarr") else u+"/"+z+"/0"; loc="/root/chksd/0"; a=feed.Arr(loc,u); EX=ThreadPoolExecutor(48); P=[]; I=[]; L=[]
for b in pq.ParquetFile(sys.argv[1]).iter_batches(256,columns=["scroll","label","grown","points_zyx"]):
    s,l,g=(b[k].to_pylist() for k in ("scroll","label","grown")); p=b["points_zyx"]; o=p.offsets.to_numpy(); v=p.values.values.to_numpy(zero_copy_only=False).reshape(-1,3)
    for i in range(len(s)):
        if s[i]==sys.argv[3] and not g[i]: q=np.unique(np.rint((v[o[i]:o[i+1]]+.5)/4-.5).astype("i4"),axis=0); P.append(q); I.append(np.full(len(q),len(L))); L.append(l[i])
P=np.concatenate(P); I=np.concatenate(I); L=np.array(L); C=P//128; R=np.zeros(len(P),"i4"); V=np.zeros(len(P),"u1"); key,inv=np.unique(C,axis=0,return_inverse=True); inv=inv.ravel()
need={tuple(int(x) for x in c+np.array(d)-1) for c in key for d in np.ndindex(3,3,3)}; list(EX.map(lambda c: a.fetch([c]),[c for c in need if min(c)>=0 and all(c[i]*128<a.shape[i] for i in range(3))]))
def one(k):
    m=np.flatnonzero(inv==k); lo=np.maximum(P[m].min(0)-1,0); n=np.minimum(P[m].max(0)+2,a.shape)-lo; f=f"/root/chksd/{k}.raw"; r=subprocess.run(["/root/maxx/out/box",loc,*map(str,lo),*map(str,n),f],capture_output=True,text=True); assert not r.returncode,r.stderr
    w=np.fromfile(f,"u1").reshape(n); os.remove(f); w=np.pad(w,1); e=P[m]-lo+1; N=np.stack([w[tuple((e+np.array(d)-1).T)] for d in np.ndindex(3,3,3)],1); V[m]=np.where(N==2,0,N).max(1); R[m]=np.where((N>127).any(1),3,np.where(((N==1)|(N>2)).any(1),1,np.where((N==2).any(1),2,0)))
list(ThreadPoolExecutor(24).map(one,range(len(key)))); print("SCRIBDENSE",sys.argv[3]); n=np.bincount(I,minlength=len(L)); S=np.stack([np.bincount(I,R==c,minlength=len(L))/n for c in (3,1,2,0)],1); M=np.stack([np.bincount(I,P[:,i],minlength=len(L))/n for i in range(3)],1)
for k in ("ink","no_ink","verso","verso_fibre","air"):
    s=S[L==k]; kn=s[:,3]<.5; q=s[kn]/(1-s[kn][:,3:]); e=q.std(0)/max(len(q),1)**.5
    if len(q): print("  %-12s %4d lines, %4d mostly on known ground: ink within 1 voxel %.1f +- %.1f %%, blank papyrus %.1f, air alone %.1f; lines with ink on half of their points or more %.1f %%"%(k,len(s),kn.sum(),100*q[:,0].mean(),100*e[0],100*q[:,1].mean(),100*q[:,2].mean(),100*(q[:,0]>=.5).mean()),flush=True)
B=np.array([-1,.0001,.1,.2,.3,.4,.5,.6,.8,1.01]); y=np.clip(((V-1.)/254-.276)/.484,0,1); print("the readers' mean, stretched (.276 to 0, .760 to 1), at the points of the lines that lie on papyrus we know, % of points: 0 | "+" ".join(f"to {b:.1f}" for b in B[2:]))
for k in ("ink","no_ink","verso"): m=(L[I]==k)&(V>0); print("  %-8s %7d points: "%(k,m.sum())+" ".join("%5.1f"%(100*v/m.sum()) for v in np.histogram(y[m],B)[0]))
if len(sys.argv)>4: np.savez_compressed(sys.argv[4],kind=L,middle=M,share=S)
shutil.rmtree("/root/chksd")
