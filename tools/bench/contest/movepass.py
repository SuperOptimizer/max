"""movepass.py IN OUT: may a moved strip (tools/onface.py) go on by itself to flattening and ink? Nothing may be worse after the move than before (docs/fibre.md, 15). Writes OUT/pass.json (every figure, and what failed) and then OUT/PASSED or OUT/HELD. IN, OUT: folders with s.txt, s.xyz.f4 and the layers"""
import sys,os,json,numpy as np
I,O=sys.argv[1:3]; G_=os.environ.get("PASSNAME","PASSED"); F=json.load(open(O+"/figures.json")); UM=float(os.environ.get("UM","9.362")); C=(8*UM*1e-4)**2; a,b=(open(f"{p}/s.txt").read().split()[:2] for p in (I,O)); h,w=map(int,b); X,Y=(np.memmap(p+"/s.xyz.f4","f4","r",shape=(h,w,3)) for p in (I,O)); m=lambda p,e: np.memmap(f"{p}/s.{e}.u8","u1","r",shape=(h,w)); g0,g1,mv,st,ia,ib=m(I,"g"),m(O,"g"),m(O,"moved"),m(O,"state"),m(I,"imp"),m(O,"imp")
bad=0; far=0.; k0=k1=i1=case=lost=new3=0
for r in range(0,h,64):
    s=np.s_[r:r+64]; x,y=np.asarray(X[s]),np.asarray(Y[s]); u,v,k,z,p,q=(np.asarray(t[s]) for t in (g0,g1,mv,st,ia,ib)); fy=np.isfinite(y).all(-1); bad+=int(((v>0)!=fy).sum()); d=2*np.linalg.norm(y-x,axis=-1); e=np.isfinite(d)&(k<254); far=max(far,float(np.abs(d[e]-k[e]/16).max(initial=0)))
    k0+=int((u>1).sum()); k1+=int((v>1).sum()); i1+=int(((q>0)&(v>1)).sum()); case+=int(((q==20)&(v>1)).sum()); lost+=int(((u>1)&(v==0)&(p==0)).sum()); new3+=int(((z==2)&(v>2)).sum())
f=lambda Z,c: 2*np.linalg.norm(np.asarray(Z[:,c-1]).astype("f8")-2*np.asarray(Z[:,c]).astype("f8")+np.asarray(Z[:,c+1]),axis=-1); ST=int(os.environ.get("STRETCH","14336")); seam=[]
for c in range(ST,w-100,ST):   # how the rows bend where two stretches meet: now, and in the strip before, there without the ground taken out since (what is torn weighs more in the rest, and that is no new kink; new nodes do count)
    q=[np.concatenate([f(Z,c+j) for j in range(-50,51,5)]) for Z in (Y,X)]; q[1][~np.isfinite(q[0])]=np.nan; seam.append([c,*(round(float(np.nanpercentile(v,99)),2) if np.isfinite(v).any() else 0. for v in q)])
def step(c):   # the rise of the mean bend in the two columns that hold a step between c-1 and c, on ground known before and after. Columns without a seam: .24 at most; a step of 2 voxels along all rows: 1.2 or more (one along a quarter of the rows can stay under the limit)
    k=((np.asarray(g0[:,c-2:c+2])>1)&(np.asarray(g1[:,c-2:c+2])>1)).astype(int); k=k[:,:-2]+k[:,1:-1]+k[:,2:]==3; return float((f(Y,c-1)-f(X,c-1))[k[:,0]].sum()+(f(Y,c)-f(X,c))[k[:,1]].sum())/max(int(k.sum()),1)
steps=[[c,round(step(c),3)] for c in range(ST,w-100,ST)]
B,A=F["before"],F["after"]; K=F["cm2"]
def holes():   # small holes as onface.py counts them, but before and after on the same ground: what became known since brings holes of its own into the count
    from scipy import ndimage as ndi; n=np.zeros(3)
    for c in range(0,w,8192):
        lo,hi=max(c-200,0),min(c+8392,w); o=[]
        for t in (g0,g1): g=np.asarray(t[:,lo:hi]); L,_=ndi.label(g<2); z=np.bincount(L.ravel()); z[0]=0; H=((z>=4)&(z<=900))[L]; o+=[H,ndi.uniform_filter(((g>1)|H).astype("f4"),41)>.93]
        q=np.s_[:,c-lo:min(c+8192,w)-lo]; B=(o[1]&o[3])[q]; n+=[(o[0][q]&B).sum(),(o[2][q]&B).sum(),B.sum()]
    return (n[:2]/max(n[2],1)).tolist()
SH=F["small_holes"]; same=None if SH[1]<=SH[0]+.002 else holes()
R={"rows and columns kept":a==b,"every grade has a place, every place a grade":bad==0,"the layer of moves is true":far<1.05,"nearer to the written face (within 1, 2, 4 voxels)":all(A[j]>=B[j] for j in (1,2,3)),"known ground kept (.97)":k1>=.97*k0,"unmarked known ground lost under .01":lost<.01*k0,"nothing geocheck calls impossible graded known":i1==0,"nothing known on the scan's case":case==0,"laid anew: likely at most":new3==0,"small holes not more":same is None or same[1]<=same[0]+.002,"over half a sheet away under .05":K["over_half_a_sheet"]<.05*K["known"],"no new kinks at the seams":all(p<=1.1*q+2 for _,p,q in seam),"no step at the seams":all(p<=.4 for _,p in steps)}
J=dict(passed=all(R.values()),failed=[k for k,v in R.items() if not v],known_cm2=[k0*C,k1*C],lost_unmarked_cm2=lost*C,marked_cm2=float((np.asarray(ib)>0).sum()*C),off_the_true_move=far,seams=seam,steps_at_the_seams=steps,small_holes_on_the_same_ground=same,figures=F); json.dump(J,open(O+"/pass.json","w"),indent=1)
[os.remove(f"{O}/{e}") for e in ("PASSED","HELD",G_) if os.path.exists(f"{O}/{e}")]; open(O+("/"+G_ if J["passed"] else "/HELD"),"w").write("\n".join(J["failed"])+"\n"); print("PASSED" if J["passed"] else "HELD: "+"; ".join(J["failed"]),"known %.0f -> %.0f cm2, lost unmarked %.1f, marked %.0f, within 1 %.3f -> %.3f"%(k0*C,k1*C,lost*C,J["marked_cm2"],B[1],A[1]))
