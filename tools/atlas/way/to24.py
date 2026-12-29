"""to24.py OUT CM0:CM1 TOP0:TOP1: on a machine: a window of PHerc0841's strip (m/u.xyz.npy, m/u.g.npy; cells of 2 voxels of the 9.366 um scan) carried into the 2.403 um scan by the published registration (transform.json, field.f32), as a strip of its own on that scan's level 2: OUT.xyz.f4, .g.u8, .txt (strip.py's PREFIX), a node every 8 voxels of 9.612 um; OUT.at.npz: where its nodes lie on the first strip (row, column)
to24.py check OUT: both scans along that surface (29 layers, 9.6 um a pixel): how far apart they lie, patch by patch of 1.2 mm, and pictures"""
import sys,os,json,numpy as np; from scipy import ndimage as ndi; sys.path[:0]=["max-wt/atlas/tools/atlas","max-wt/atlas/tools"]
UM,UF=9.366,2.403; n8=8*UM*1e-4
def moved(p):   # z y x in the 9.366 um scan's voxels -> z y x in the 2.403 um scan's voxels
    J=json.load(open("reg/field.json")); D=np.fromfile("reg/field.f32","<f4").reshape(J["shape"]).astype("f8"); o=np.array(J["origin_xyz"]); q=p[...,::-1]; g=(q-o)/J["spacing"]; d=np.stack([ndi.map_coordinates(D[...,k],[g[...,2],g[...,1],g[...,0]],order=1,mode="nearest") for k in range(3)],-1); T=np.array(json.load(open("reg/transform.json"))["transformation_matrix"]); m=(q+d-T[:3,3])@np.linalg.inv(T[:3,:3]).T; return m[...,::-1],((g>=0)&(g<=np.array(J["shape"][2::-1])-1)).all(-1)
def make(O,c,t):
    X=np.load("m/u.xyz.npy",mmap_mode="r"); G=np.load("m/u.g.npy",mmap_mode="r"); r0,r1=[int(v/n8) for v in t]; c0,c1=[int(v/n8) for v in c]; f=4*UF/UM; h,w=int((r1-r0)/f),int((c1-c0)/f); y,x=np.meshgrid(np.arange(h)*f,np.arange(w)*f,indexing="ij"); a=np.array(X[r0:r1+2,c0:c1+2],"f8")*2-.5; g=np.array(G[r0:r1+2,c0:c1+2]); k=np.isfinite(a[...,0]); i=ndi.distance_transform_edt(~k,return_distances=False,return_indices=True); a=a[tuple(i)]
    v=np.stack([ndi.map_coordinates(a[...,q],[y,x],order=1) for q in range(3)],-1); ok=ndi.map_coordinates(k.astype("f4"),[y,x],order=1)>.999; g=g[np.rint(y).astype(int),np.rint(x).astype(int)]; m,inside=moved(v); ok&=inside; l2=(m-1.5)/4; print(O,h,"x",w,"nodes; inside the registration's grid %.3f"%inside.mean(),"z of the fine scan %.0f..%.0f"%(m[...,0].min(),m[...,0].max()),"grade>=2 %.3f"%((g>=2)&ok).mean())
    e=np.linalg.norm(np.diff(l2,axis=1),axis=-1); print("step between nodes, voxels of level 2 (8 is right): median %.2f, 5th..95th %.2f..%.2f"%(np.median(e),*np.percentile(e,(5,95))))
    z=((l2+.5)/2).astype("f4"); z[~ok]=np.nan; z.tofile(O+".xyz.f4"); np.where(ok,g,0).astype("u1").tofile(O+".g.u8"); open(O+".txt","w").write(f"{h} {w}\n"); np.savez_compressed(O+".at.npz",r=(r0+y).astype("f4"),c=(c0+x).astype("f4"),coarse=v.astype("f4"),fine=m.astype("f4"),ok=ok,g=g)
def cut(url,P,d,px=8,L=14):   # P [h,w,3] nodes in voxels of url's level: layers -L..L one voxel apart towards n = d_row x d_col, px pixels a node
    import ct; from zr import read; sh,c,_=ct.meta(url,d); h,w=P.shape[:2]; s=np.meshgrid(np.arange((h-1)*px)/px,np.arange((w-1)*px)/px,indexing="ij"); v=np.stack([ndi.map_coordinates(P[...,q],s,order=1) for q in range(3)],-1); N=np.cross(np.gradient(v,axis=0),np.gradient(v,axis=1)); N=ndi.gaussian_filter(N,(8,8,0)); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9; o=np.zeros((2*L+1,*v.shape[:2]),"u1"); S=256; jobs=[(i,j) for i in range(0,v.shape[0],S) for j in range(0,v.shape[1],S)]; K=[]
    for q in (-L-2,0,L+2): K.append(np.unique(np.floor((v[::4,::4]+N[::4,::4]*q)/c).astype(int).reshape(-1,3),axis=0))
    K=np.unique(np.concatenate(K),axis=0); K=np.unique((K[:,None]+np.array([[a,b,e] for a in (-1,0,1) for b in (-1,0,1) for e in (-1,0,1) if abs(a)+abs(b)+abs(e)<2])).reshape(-1,3),axis=0); print(url.split("/volumes/")[1][:20],"pieces",len(K),ct.get(url,d,K,64),"%.2f GB"%(ct.GOT[1]/1e9),flush=True)
    global W; W=(d,v,N,o.shape,S,L,sh); import multiprocessing as mp
    with mp.get_context("fork").Pool(12) as e:
        for (i,j),b in zip(jobs,e.imap(part,jobs)): o[:,i:i+S,j:j+S]=b
    return o
def part(a):
    from zr import read; d,v,N,_,S,L,sh=W; i,j=a; q=v[i:i+S,j:j+S]; n=N[i:i+S,j:j+S]; b=np.zeros((2*L+1,*q.shape[:2]),"u1"); R=64
    for y in range(0,q.shape[0],R):   # small squares: the turn bends, and a box round a large one is mostly empty
        for x in range(0,q.shape[1],R):
            u,m=q[y:y+R,x:x+R],n[y:y+R,x:x+R]; E=np.concatenate([(u-m*(L+1)).reshape(-1,3),(u+m*(L+1)).reshape(-1,3)]); lo=np.floor(E.min(0)-1).astype(int).clip(0); hi=np.minimum(np.ceil(E.max(0)).astype(int)+2,sh)
            if (hi-lo<=1).any() or np.prod((hi-lo).astype(float))>4e8: continue
            V=read(d,*map(int,lo),*map(int,hi-lo)).astype("f4")
            for k in range(-L,L+1): b[k+L,y:y+R,x:x+R]=np.rint(ndi.map_coordinates(V,[*np.moveaxis(u+m*k-lo,-1,0)],order=1,mode="constant"))
    return b
def check(O):
    import ct; z=np.load(O+".at.npz"); B="https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0"; F=ct.url("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/2")
    a=cut(B,z["coarse"].astype("f8"),O+".ctA"); b=cut(F,(z["fine"].astype("f8")-1.5)/4,O+".ctB"); np.save(O+".A.npy",a); np.save(O+".B.npy",b); H=lambda q:(lambda s:s-ndi.gaussian_filter(s,(0,10,10)))(q.astype("f4")); S=128; R=[]
    for i in range(0,a.shape[1]-S+1,S):
        for j in range(0,a.shape[2]-S+1,S):
            p,q=H(a[4:25,i:i+S,j:j+S]),H(b[4:25,i:i+S,j:j+S]); w=np.hanning(S)[None,:,None]*np.hanning(S)[None,None]*np.hanning(23)[1:-1,None,None]; p,q=(p-p.mean())*w,(q-q.mean())*w; f=np.fft.irfftn(np.fft.rfftn(p,(42,2*S,2*S))*np.conj(np.fft.rfftn(q,(42,2*S,2*S))),(42,2*S,2*S))/np.sqrt((p*p).sum()*(q*q).sum()+1e-9); m=np.r_[0:41]; k=np.unravel_index(np.argmax(np.where(np.abs(np.fft.fftfreq(2*S)*2*S)[None,:,None]<40,f,-1)),f.shape); s=[v-n if v>n//2 else v for v,n in zip(k,f.shape)]; R.append((i,j,*s,float(f.max()),float(f[0,0,0])))
    R=np.array(R); np.save(O+".shift.npy",R); k=R[:,5]>.35; print(len(R),"patches, %d with a clear match (r > .35)"%k.sum(),"; r median %.2f"%np.median(R[:,5]))
    for n,c in (("depth",2),("down the strip",3),("along the strip",4)): print("  %-16s median %+.0f um, 10th..90th %+.0f..%+.0f um"%(n,np.median(R[k,c])*9.4,*(np.percentile(R[k,c],(10,90))*9.4)))
if __name__=="__main__":
    if sys.argv[1]=="check": check(sys.argv[2])
    else: make(sys.argv[1],*[[float(v) for v in a.split(":")] for a in sys.argv[2:4]])
