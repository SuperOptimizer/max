"""cols.py ID [mask TURN]: a strip's columns by eye (strips/ID/cols.txt: number, left cm, right cm, top row, bottom row, clear|parts|weak, note) as columns.tsv; node.npy, the core side's mean p a node (u8, 0 not read, else 1 + 254 p); mask.npy, the dark patches by 0211's rule (mean p over a round window of 4 mm across the half fall over .45, grown by 2 mm); points.npz, the strip's read nodes inside the columns' stretch of strip: zyx (int16, voxels of the scan), rc, col (0: outside every column), dark (1 also where new/ID/s.air.u8 says that the ground lies on nothing). Without cols.txt: the points of the whole strip, col 0, no columns.tsv; with cols.txt and --list: columns.tsv alone"""
import glob,json,os,sys,numpy as np,pyarrow.parquet as pq; from concurrent.futures import ProcessPoolExecutor; from scipy import ndimage as ndi
N=sys.argv[1]; D=f"strips/{N}/"; J=json.load(open(f"new/{N}/d/strip.json")); H,W=J["h"],J["w"]; f=8*J["um"]/9.362; CM=8e-4*J["um"]; mm=CM*10; K=["v3_core","v4_core","st_core"]
def one(p):
    t=pq.read_table(p,columns=["top","left","width","height"]+K); o=[]
    for i in range(t.num_rows):
        T,L,w,h=(t.column(k)[i].as_py() for k in ("top","left","width","height")); A=[np.frombuffer(t.column(k)[i].as_buffer(),"u1").reshape(h,w) for k in K]; k=np.min(A,0)>0; v=(np.sum(A,0,dtype="f4")-3)/762*k
        y,x=((T+np.arange(h)+.5)/f).astype(int),((L+np.arange(w)+.5)/f).astype(int); a,b=y[0],x[0]; yy,xx=np.flatnonzero(np.r_[1,np.diff(y)]),np.flatnonzero(np.r_[1,np.diff(x)]); r=lambda z:np.add.reduceat(np.add.reduceat(z.astype("f4"),yy,0),xx,1); o.append((a,b,r(v),r(k)))
    return o
if __name__=="__main__":
    HAVE=os.path.exists(D+"cols.txt")
    if "--list" in sys.argv:
        with open(D+"columns.tsv","w",newline="\n") as o:
            o.write("column\tleft_cm\tright_cm\tcolumn_from\tcolumn_to\trow_from\trow_to\tclear\tnote\n")
            for l in open(D+"cols.txt",encoding="utf8").read().splitlines(): n,a,b,r0,r1,w,t=l.split("\t"); o.write("\t".join([n,a,b,str(round(float(b)/CM)),str(round(float(a)/CM)),r0,r1,w,t])+"\n")
        raise SystemExit
    S=np.zeros((H+2,W+2),"f4"); C=np.zeros((H+2,W+2),"f4")
    with ProcessPoolExecutor(6) as e:
        for o in e.map(one,sorted(glob.glob(D+"maps/*.parquet"))):
            for a,b,q,n in o: S[a:a+q.shape[0],b:b+q.shape[1]]+=q[:H+2-a,:W+2-b]; C[a:a+q.shape[0],b:b+q.shape[1]]+=n[:H+2-a,:W+2-b]
    k=C[:H,:W]>=.3*f*f; p=np.where(k,S[:H,:W]/np.maximum(C[:H,:W],1),0); np.save(D+"node.npy",np.where(k,1+np.rint(254*p),0).astype("u1")); s=4/mm/2.355; g=np.zeros((H,W),"f4"); R=int(round(2/mm)); B=np.zeros((H,W),bool)
    for a in range(0,W,8000):
        i,j=max(0,a-200),min(W,a+8200); q=ndi.gaussian_filter(p[:,i:j],s)/np.maximum(ndi.gaussian_filter(k[:,i:j].astype("f4"),s),.05); q[~k[:,i:j]]=0; d=(ndi.distance_transform_edt(~(q>.45))<=R)&k[:,i:j] if (q>.45).any() else np.zeros(q.shape,bool); e=min(W,a+8000); g[:,a:e]=q[:,a-i:e-i]; B[:,a:e]=d[:,a-i:e-i]
    if os.path.exists(f"new/{N}/s.air.u8"): z=(np.array(np.memmap(f"new/{N}/s.air.u8","u1","r",shape=(H,W)))>0)&k; print("on nothing: %.1f cm2"%(z.sum()*CM*CM)); B|=z
    np.save(D+"mask.npy",np.packbits(B)); o=open(D+"columns.tsv" if HAVE else os.devnull,"w",newline="\n"); o.write("column\tleft_cm\tright_cm\tcolumn_from\tcolumn_to\trow_from\trow_to\tclear\tnote\n"); L=[]
    for l in (open(D+"cols.txt",encoding="utf8").read().splitlines() if HAVE else []):
        n,a,b,r0,r1,w,t=l.split("\t"); c0,c1=round(float(b)/CM),round(float(a)/CM); r0,r1=int(r0),int(r1); L.append((int(n),c0,c1,r0,r1)); o.write("\t".join([n,a,b,str(c0),str(c1),str(r0),str(r1),w,t])+"\n"); q=k[r0:r1,c0:c1]; print(n,w,"read %.2f dark %.2f"%(q.mean(),(B[r0:r1,c0:c1]&q).sum()/max(q.sum(),1)),end="; ")
    o.close(); A0,A1=(max(0,min(v[1] for v in L)-150),min(W,max(v[2] for v in L)+150)) if L else (0,W); X=np.load(D+"geo/s.xyz.npy",mmap_mode="r") if os.path.exists(D+"geo/s.xyz.npy") else np.memmap(f"new/{N}/s.xyz.f4","f4","r",shape=(H,W,3)); Q=np.zeros((H,W),"u1")
    for n,c0,c1,r0,r1 in L: Q[r0:r1,c0:c1]=n
    P=[]
    for a in range(A0,A1,8000):
        e=min(a+8000,A1); x=np.array(X[:,a:e]); v=k[:,a:e]&np.isfinite(x).all(-1); r,c=np.nonzero(v); P.append((np.rint(x[v]*2-.5).astype("i2"),np.stack([r,c+a],1).astype("i4"),Q[:,a:e][v],B[:,a:e][v]))
    z,rc,col,dark=(np.concatenate(v) for v in zip(*P)); np.savez_compressed(D+"points.npz",zyx=z,rc=rc,col=col,dark=dark); print("\n",len(z),"points",z.min(0),z.max(0),"in columns %.2f, dark %.3f, dark inside the columns %.3f"%((col>0).mean(),dark.mean(),dark[col>0].mean() if L else 0),"cm2 %.0f"%(len(z)*CM*CM))
