"""agree.py ID [N 12]: windows of 12 mm on a stack's sheets, both faces, ranked by how well the three nets agree on marks (the least of the three pairs' correlations at .15 mm, 2 to 35 % marked): new/ID/agree.jpg, a row a window: mean, V3, V4, Studio, each face as someone before it sees it"""
import sys,glob,numpy as np,pyarrow.parquet as pq; from PIL import Image,ImageDraw,ImageFont; from scipy import ndimage as ndi
I=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 12; K=8; W=160; S=80; L=[]; T={}
for f in sorted(glob.glob(f"new/{I}/out/maps/*.parquet")):
    for r in pq.read_table(f).to_pylist():
        for face in ("large_y","small_y"):
            V=[]
            for n in ("v3","v4","st"):
                a=np.frombuffer(r[f"{n}_{face}"],"u1").reshape(r["height"],r["width"]); h,w=(d//K*K for d in a.shape); a=a[:h,:w]; k=(a>0).reshape(h//K,K,w//K,K).sum((1,3)); V.append(np.where(k>K*K/3,((a.astype("f4")-1).clip(0).reshape(h//K,K,w//K,K).sum((1,3)))/np.maximum(k,1)/252,np.nan))
            V=np.stack(V); V=V if face=="large_y" else V[:,:,::-1]; T[r["id"],face]=V; ok=np.isfinite(V).all(0); G=np.stack([ndi.gaussian_filter(np.nan_to_num(v),2) for v in V])
            for y in range(0,max(1,V.shape[1]-W//2),S//2):
                for x in range(0,max(1,V.shape[2]-W//2),S//2):
                    q=np.s_[y:y+W,x:x+W]; m=ok[q]
                    if m.sum()<W*W*.4: continue
                    g=G[(slice(None),)+q][:,m]; b=(g>.4).mean(1); c=np.corrcoef(g); s=min(c[0,1],c[0,2],c[1,2])
                    if .02<=b.min() and b.max()<=.35: L.append((float(s),r["id"],face,y,x,b.round(3).tolist()))
L.sort(reverse=True); P=[]
for l in L:
    if all(l[1:3]!=p[1:3] or max(abs(l[3]-p[3]),abs(l[4]-p[4]))>=W*.6 for p in P): P.append(l)
    if len(P)==N: break
print(len(L),"windows; the least correlation of all: median %.2f"%np.median([l[0] for l in L])); F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",18); Z=2; C=2; O=Image.new("L",(C*(4*(W*Z+6)+20),-(-N//C)*(W*Z+34)),255); D=ImageDraw.Draw(O)
for i,(s,n,face,y,x,b) in enumerate(P):
    print(f"{s:.2f} {n} {face} row {y*K} column {x*K} marked {b}"); V=T[n,face][:,y:y+W,x:x+W]; X=i%C*(4*(W*Z+6)+20); Y=i//C*(W*Z+34); D.text((X+4,Y+6),f"{i+1}: {n} {face}  .{int(s*100):02d}   mean | V3 | V4 | Studio   (12 mm)",0,font=F)
    for j,v in enumerate((V.mean(0),*V)): a=np.where(np.isfinite(v),255-215*np.clip((np.nan_to_num(v)-.05)/.8,0,1),200).astype("u1"); O.paste(Image.fromarray(a).resize((a.shape[1]*Z,a.shape[0]*Z),Image.BICUBIC),(X+j*(W*Z+6),Y+30))
O.save(f"new/{I}/agree.jpg",quality=90); print(O.size)
