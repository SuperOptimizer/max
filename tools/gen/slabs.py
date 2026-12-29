"""slabs.py PACK ROOT OUT [UNIT..]: (on the bench's machine) the bench's places as pieces of sheet: each chosen cell's labelled sheets cut out along their own labels, up to three a cell. A labelled voxel of the cell is drawn; the labelled face round it is followed outwards (a plane from the voxels within 14, then polynomials of
degree 2 to 4 on the face's voxels within 6 of the last fit, then what is left smoothed over 3 pixels); the scan is read along it (trilinear, 9.6 um, 32 layers by 256 x 256) and the labels as the most of 7 layers round the face: 0 unknown, 1 blank of the written face, 2 ink. Which side of the slab is outside is not kept (the normal's sign is chance).
Out: UNIT-tr|va.ct (u8, n x 32 x 256 x 256), of the scored ones .c8 (the same from the q 8 copies), .lab (n x 256 x 256), .json (cells)"""
import sys,os,json,subprocess,numpy as np
from multiprocessing import Pool
from scipy.ndimage import map_coordinates,gaussian_filter
P,R,O=sys.argv[1:4]; U=json.load(open(P+"/units.json")); W=256; D=32; BOX=R+"/max/out/box"; os.makedirs(O,exist_ok=True)
def rd(z,lo,m):
    t=f"/dev/shm/box-{os.getpid()}.raw"; subprocess.run([BOX,z,*map(str,lo),*map(str,m),t],check=True); a=np.fromfile(t,"u1").reshape(m); os.remove(t); return a
def mono(a,b,g): return np.stack([a**i*b**j for i in range(g+1) for j in range(g+1-i)],-1)
def along(V,E,N,ds,o,at=(0,0,0)): return map_coordinates(V,[E[x]-at[x]+(ds[:,None,None]*N[x]).astype("f4") for x in range(3)],order=o,output="u1",cval=0,prefilter=False)
def cell(j):
    n,kind,c=j; u=U[n]; s=9.6/u["um"]; sh=np.array(u["shape"]); c=np.array(c); lo=np.maximum(c*128-128,0); m=np.minimum(c*128+256,sh)-lo; rng=np.random.default_rng([11,*n.encode(),*c.tolist()])
    q=f"{R}/ct/{'/'.join(u['scan'].split('/')[2:])}" if "/" in u["scan"] else f"{R}/frag/{n}/ct.zarr"; q8=q.replace(R+"/ct/",R+"/ct8/").replace(R+"/frag/",R+"/frag8/")
    L=rd(f"{R}/lab/{u['lab']}.zarr",lo,m); F=np.argwhere((L==1)|(L>2)); d=c*128-lo; X=F[((F>=d)&(F<d+128)).all(1)].astype("f4"); Z=F[::max(1,len(F)//90000)].astype("f4"); free=np.ones(len(X),bool); T=[]; g=(np.arange(W)-W/2+.5)*s; GA,GB=np.meshgrid(g,g,indexing="ij")
    for k in range(6):
        I=np.nonzero(free)[0]
        if len(I)<1500 or len(T)==3: break
        p=X[rng.choice(I)]; Y=X-p; e=np.linalg.eigh(np.cov(Y[(Y**2).sum(1)<14**2].T)); N=e[1][:,0]
        if e[0][0]>.25*e[0][1]: free[(Y**2).sum(1)<14**2]=False; continue   # (no single sheet here)
        t=rng.normal(size=3); a=t-t@N*N; a/=np.linalg.norm(a); b=np.cross(N,a); Q=Z-p; A,Bb,h=Q@a,Q@b,Q@N; f=np.zeros_like(h); z=0
        for r,dg in ((14,1),(24,2),(40,2),(64,3),(96,3),(1.1*W/2*s,4)):
            i=np.nonzero((abs(A)<r)&(abs(Bb)<r)&(abs(h-f)<(3 if dg==1 else 6)))[0]
            if len(i)<60: break
            if len(i)>20000: i=rng.choice(i,20000,replace=False)
            M=mono(A[i]/r,Bb[i]/r,dg); w=np.linalg.solve(M.T@M+1e-4*len(i)*np.eye(M.shape[1]),M.T@h[i]); f=mono(np.clip(A/r,-1.3,1.3),np.clip(Bb/r,-1.3,1.3),dg)@w; z=r; G=dg
        if not z: free[(Y**2).sum(1)<14**2]=False; continue
        i=(abs(A)<W/2*s)&(abs(Bb)<W/2*s)&(abs(h-f)<6); ia,ib=((A[i]/s+W/2).astype(int).clip(0,W-1),(Bb[i]/s+W/2).astype(int).clip(0,W-1)); cn=np.zeros((W,W),"f4"); rs=np.zeros((W,W),"f4"); np.add.at(cn,(ia,ib),1); np.add.at(rs,(ia,ib),(h-f)[i]); cn,rs=gaussian_filter(cn,3),gaussian_filter(rs,3)
        H=mono(np.clip(GA/z,-1.3,1.3),np.clip(GB/z,-1.3,1.3),G)@w+rs/(cn+.05); A,Bb,h=Y@a,Y@b,Y@N; f=mono(np.clip(A/z,-1.3,1.3),np.clip(Bb/z,-1.3,1.3),G)@w; free&=~((abs(A)<100*s)&(abs(Bb)<100*s)&(abs(h-f)<9)); free[(Y**2).sum(1)<9]=False
        E=[(p[x]+GA*a[x]+GB*b[x]+H*N[x]).astype("f4") for x in range(3)]   # the face, pixel by pixel
        l=along(L,E,N,np.arange(-3,4.),0); lab=np.where((l>127).any(0),2,np.where((l==1).any(0),1,0)).astype("u1"); q0=W//4
        if (lab[q0:-q0,q0:-q0]>0).sum()<800: continue
        ds=(np.arange(D)-D/2+.5)*s; e=[np.stack([E[x]+t*N[x] for t in (ds[0],ds[-1])]) for x in range(3)]; g0=np.array([max(int(v.min())-1,0) for v in e]); g1=np.array([min(int(v.max())+3,m[x]) for x,v in enumerate(e)]); T.append((E,N,lab,g0,g1))
    if not T: return n,kind,c.tolist(),[]
    g0=np.min([t[3] for t in T],0); g1=np.max([t[4] for t in T],0); V=[rd(z,lo+g0,g1-g0) for z in ((q,q8 if os.path.exists(q8) else q) if kind=="va" else (q,))]; out=[tuple(along(v,E,N,ds,1,g0) for v in V)+(lab,) for E,N,lab,_,_ in T]
    return n,kind,c.tolist(),out
if __name__=="__main__":
    J=[]
    for n in sys.argv[4:] or [n for n in U if U[n]["fold"]>=0]:
        for kind in ("va","tr"):
            z=f"{P}/{n}-{kind}-c8.zarr"
            if not os.path.isdir(z): continue
            for f in os.listdir(z):
                if f==".zarray": continue
                o=np.array([int(x) for x in f.split(".")])*8; a=np.fromfile(z+"/"+f,"u1").reshape(8,16,8,16,8,16).any((1,3,5)); J+=[(n,kind,(o+k).tolist()) for k in np.argwhere(a)]
    np.random.default_rng(3).shuffle(J); J=sorted(J,key=lambda j:j[1]!="va"); H={}; K={}; i=0
    def flush(): [fh.flush() for v in H.values() for fh in v]; [json.dump(v,open(f"{O}/{k}.json","w")) for k,v in K.items()]; print(i,"/",len(J),sum(map(len,K.values())),"slabs",flush=True)
    with Pool(int(os.environ.get("JOBS","11"))) as pool:
        for n,kind,c,out in pool.imap_unordered(cell,[tuple(j) for j in J],chunksize=2):
            for l in out:
                k=f"{n}-{kind}"
                if k not in H: H[k]=[open(f"{O}/{k}.{x}","wb") for x in (("ct","c8","lab") if kind=="va" else ("ct","lab"))]; K[k]=[]
                for fh,v in zip(H[k],l): v.tofile(fh)
                K[k].append(c)
            i+=1
            if i%200==0: flush()
    flush(); print({k:len(v) for k,v in K.items()}); print("SLABSDONE")
