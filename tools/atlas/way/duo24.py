"""duo24.py CM0:CM1 TOP0:TOP1 MAPS.npy(cm0:cm1:top0:top1) NAME=FILE:KEY ...: the mean of the three nets on the 9.4 um scan over other nets' maps on the 2.4 um scan, same place, same size (9.362 um a pixel); each stretched from its own median to its 99.5th percentile in the picture; numbers: how the maps go together"""
import sys,numpy as np; from scipy import ndimage as ndi; from PIL import Image,ImageDraw,ImageFont
c0,c1=map(float,sys.argv[1].split(":")); t0,t1=map(float,sys.argv[2].split(":")); f,b=sys.argv[3].split("@"); a0,a1,b0,b1=map(float,b.split(":")); px=lambda a:int(a*1e4/9.362)
V=np.load(f,mmap_mode="r"); print("maps",V.shape); V=np.array(V[:,px(t0)-px(b0):px(t1)-px(b0),px(c0)-px(a0):px(c1)-px(a0)]); H,W=V.shape[1:]; ok=V.min(0)>0; M=np.where(ok,(V.astype("f4").mean(0)-1)/254,np.nan); L=[("Mean of Reader V3, Reader V4 and Studio, 9.4 um scan",M)]; z=np.load("fine/w.at.npz"); r0,q0=z["r"][0,0],z["c"][0,0]; s=8*9.366/9.362; st=(z["r"][1,0]-r0)*s/8
y,x=np.meshgrid((np.arange(H)+px(t0)+.5-r0*s)/st-.5,(np.arange(W)+px(c0)+.5-q0*s)/st-.5,indexing="ij")
for a in sys.argv[4:]:
    n,b=a.split("="); g,k=b.split(":"); m=np.load(g)[k]; o=ndi.map_coordinates(m.astype("f4"),[y,x],order=1,cval=0); e=ndi.map_coordinates((m>0).astype("f4"),[y,x],order=1,cval=0)>.999; L.append((n,np.where(e,(o-1)/254,np.nan)))
F=ImageFont.truetype("/root/a80a/cl/font.ttf",44) if __import__("os").path.exists("/root/a80a/cl/font.ttf") else ImageFont.load_default(44); G=Image.new("L",(W,(H+130)*len(L)+40),255); D=ImageDraw.Draw(G)
for i,(n,m) in enumerate(L):
    lo,hi=np.nanpercentile(m,(50,99.5)); g=np.where(np.isfinite(m),255*(1-np.clip((np.nan_to_num(m)-lo)/(hi-lo),0,1)),200).astype("u1"); Y=i*(H+130); G.paste(Image.fromarray(np.ascontiguousarray(g[:,::-1])),(0,Y+110)); D.text((8,Y+4),n,fill=0,font=F)
    for q in range(int(np.ceil(c0)),int(c1)+1):
        u=W-1-(px(q)-px(c0)); D.line((u,Y+92,u,Y+110),fill=0,width=4); 80<u<W-80 and D.text((u,Y+50),f"{q} cm",fill=0,font=F,anchor="ma")
B=lambda m:ndi.zoom(np.nan_to_num(m),.25,order=1); k=np.all([ndi.zoom(np.isfinite(m).astype("f4"),.25,order=1)>.99 for _,m in L],0); Z=[B(m)[k] for _,m in L]; print("read by all %.2f cm2; correlation at 37 um a pixel with the mean of the three:"%(k.sum()*(4*9.362e-4)**2),{n:round(float(np.corrcoef(Z[0],q)[0,1]),3) for (n,_),q in zip(L[1:],Z[1:])}); T=Z[0]>.5
print("where the three say over .5 (%.3f of the ground):"%T.mean(),{n:"rank of its answer %.2f"%(np.searchsorted(np.sort(q[~T]),q[T]).mean()/(~T).sum()) for (n,_),q in zip(L[1:],Z[1:])})
G.save("fine/duo.jpg",quality=92); w=G.resize((G.width*3//4,G.height*3//4),Image.LANCZOS); w.save("fine/small-duo.jpg",quality=85); print(G.size)
