"""cutnear.py SCROLL WORD MM VOL.zarr ..: takes the labels away within MM of the held-out boxes of SCROLL whose reason (data/heldout-ink.tsv, last column) has WORD in it, on the face they lie on and on every turn beside it: the voxels become 0 (not known) in VOL.zarr, and VOL-c8.zarr (the greatest over 8^3) is written anew where it changes. The boxes are those of the scan the volume names. Running it twice changes nothing more.
For the last test, w029 of PHerc1667: cutnear.py PHerc1667 w029 3 BOX.zarr .."""
import json,os,sys,numpy as np,numcodecs
SC,WD,MM=sys.argv[1],sys.argv[2],float(sys.argv[3]); L=[l.rstrip("\n").split("\t") for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"../../../data/heldout-ink.tsv"),encoding="utf8") if l[0]!="#"]
for V in sys.argv[4:]:
    V=V.rstrip("/"); A=json.load(open(V+"/.zattrs")); Z=json.load(open(V+"/.zarray")); n=Z["chunks"][0]; C=numcodecs.get_codec(Z["compressor"]); scan,lv=A["scan"].rsplit("/",1); q=2**int(lv); um=A["voxel_um"]; B=[]
    for c in L:
        if "ink" in c[0].split(",") and c[1]==SC and c[2]==scan.split("-")[0] and WD in c[-1]: m=MM*1000/um; B.append([float(v)/q-m for v in c[4:7]]+[float(v)/q+m for v in c[7:10]])
    assert B,(V,"no held-out box of this scan has that word"); B=np.array(B); W=V[:-5]+"-c8.zarr"; z8=json.load(open(W+"/.zarray")); n8=z8["chunks"][0]; C8=numcodecs.get_codec(z8["compressor"]); cut=tot=0; new={}
    for f in sorted(os.listdir(V)):
        if f[0]==".": continue
        k=np.array([int(v) for v in f.split(z8.get("dimension_separator","."))])*n; b=B[((B[:,:3]<k+n)&(B[:,3:]>=k)).all(1)]
        if not len(b): continue
        v=np.frombuffer(C.decode(open(f"{V}/{f}","rb").read()),"u1").reshape(n,n,n).copy(); t=int((v>0).sum())
        for x in b: lo=np.clip(np.floor(x[:3]-k),0,n).astype(int); hi=np.clip(np.ceil(x[3:]-k)+1,0,n).astype(int); v[tuple(slice(i,j) for i,j in zip(lo,hi))]=0
        e=t-int((v>0).sum()); tot+=t; cut+=e
        if e: open(f"{V}/{f}.t","wb").write(C.encode(np.ascontiguousarray(v))) if v.any() else None; os.replace(f"{V}/{f}.t",f"{V}/{f}") if v.any() else os.remove(f"{V}/{f}"); new[tuple(k//8)]=v.reshape(n//8,8,n//8,8,n//8,8).max((1,3,5))
    G={}
    for k,v in new.items():
        e=tuple(int(x)//n8 for x in k)
        if e not in G: p=f"{W}/{'.'.join(map(str,e))}"; G[e]=np.frombuffer(C8.decode(open(p,"rb").read()),"u1").reshape(n8,n8,n8).copy() if os.path.exists(p) else np.zeros((n8,)*3,"u1")
        o=[int(x)%n8 for x in k]; G[e][tuple(slice(i,i+n//8) for i in o)]=v
    for e,g in G.items(): p=f"{W}/{'.'.join(map(str,e))}"; open(p+".t","wb").write(C8.encode(np.ascontiguousarray(g))); os.replace(p+".t",p)
    print(V,"%d boxes, %d voxels taken away, %d of the touched chunks' %d stay"%(len(B),cut,tot-cut,tot),flush=True)
