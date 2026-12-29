"""pair.py ID SCANTIME CM0 CM1 ROW0 ROW1 OUT [BY]: one piece of our strip twice at one scale (half a node a pixel, some 38 um), as a reader sees the core side: above the team's published ink maps, taken from its own segments by where they lie in the scan; below ours. The same greys: white .1 and less, black .9 and more"""
import sys,os,json,numpy as np,tifffile; A=sys.argv[:]; N,ST,c0,c1,r0,r1,O=A[1:8]; BY=A[8] if len(A)>8 else ""; sys.argv=["published.py","none",N,"",""]; sys.path[:0]=["strips"]; from published import old; from win import *; from PIL import Image,ImageDraw,ImageFont; from scipy.spatial import cKDTree; from scipy import ndimage as ndi; Image.MAX_IMAGE_PIXELS=None
J=json.load(open(f"new/{N}/d/strip.json")); H,W,um=J["h"],J["w"],J["um"]; cm=8e-4*um; f=2**int(J["scan"][-1]); a,b=round(float(c0)/cm),round(float(c1)/cm); r0,r1=int(r0),min(int(r1),H); T=f"strips/{N}/team/"
X=np.memmap(f"new/{N}/s.xyz.f4","f4","r",shape=(H,W,3)); g=np.memmap(f"new/{N}/s.g.u8","u1","r",shape=(H,W)); x=np.array(X[r0:r1,a:b])*2-.5; k=np.isfinite(x).all(-1)&(np.array(g[r0:r1,a:b])>0); x[~k]=np.nan; h,w=k.shape
yy,xx=np.meshgrid((np.arange(2*h)+.5)/2-.5,(np.arange(2*w)+.5)/2-.5,indexing="ij"); i,j=np.clip(np.floor(yy).astype(int),0,h-2),np.clip(np.floor(xx).astype(int),0,w-2); u,v=np.clip(yy-i,0,1)[...,None],np.clip(xx-j,0,1)[...,None]; q=(x[i,j]*(1-u)+x[i+1,j]*u)*(1-v)+(x[i,j+1]*(1-u)+x[i+1,j+1]*u)*v; ok=np.isfinite(q).all(-1); q=q[ok]; P=np.full(len(q),np.nan); E=np.full(len(q),9.)
tq=cKDTree(q[::9]); S=np.load(T+"seg.npy",mmap_mode="r")[r0:r1,a:b]; L=[l.split("\t") for l in open(T+"list.tsv").read().splitlines()[1:]]; used=[]
for l in L:
    n=int(l[0]); 
    if (S==n).sum()<.03*S.size or not os.path.exists(T+l[1]+"/ink.jpg"): continue
    G=np.stack([tifffile.imread(f"{T}{l[1]}/{z}.tif") for z in "zyx"],-1).astype("f8"); o=(G>0).all(-1); G[~o]=np.nan; G=old(G,J["scroll"],BY); gh,gw=o.shape; I=np.asarray(Image.open(T+l[1]+"/ink.jpg").convert("L")); ih,iw=I.shape
    lo,hi=q.min(0)-9,q.max(0)+9; GG=(G+.5)/f-.5; near=o&(GG>lo).all(-1)&(GG<hi).all(-1); near[near]=np.isfinite(tq.query(GG[near],distance_upper_bound=30,workers=8)[0]); near=ndi.binary_dilation(near); ry,rx=np.flatnonzero(near.any(1)),np.flatnonzero(near.any(0)); y0,y1,x0,x1=int(ry[0]*ih/gh),int(min(ih,(ry[-1]+2)*ih/gh)),int(rx[0]*iw/gw),int(min(iw,(rx[-1]+2)*iw/gw))
    pp,vv=[],[]
    for t in range(x0,x1,3000):
        Y,Z=np.meshgrid(np.arange(y0,y1),np.arange(t,min(t+3000,x1)),indexing="ij"); u,v=np.clip((Y+.5)*gh/ih-.5,0,gh-1.001),np.clip((Z+.5)*gw/iw-.5,0,gw-1.001); i,j=u.astype(int),v.astype(int); w_=near[i,j]; Y,Z,u,v,i,j=(t_[w_] for t_ in (Y,Z,u,v,i,j)); u=(u-i)[...,None]; v=(v-j)[...,None]; p=((G[i,j]*(1-u)+G[i+1,j]*u)*(1-v)+(G[i,j+1]*(1-u)+G[i+1,j+1]*u)*v+.5)/f-.5; m=np.isfinite(p).all(-1)&(p>lo).all(-1)&(p<hi).all(-1)
        if not m.any(): continue
        pp.append(p[m].astype("f4")); vv.append(I[Y[m],Z[m]])
    if not pp: continue
    pp,vv=np.concatenate(pp),np.concatenate(vv); d,e=cKDTree(pp,balanced_tree=False,compact_nodes=False).query(q,distance_upper_bound=8,workers=12); z=d<E; P[z]=vv[e[z]]/255.; E[z]=d[z]; print(l[1][:20],len(pp),"pixels near",flush=True)
    used.append(l[1].split("-")[1].split("_")[0])
M=np.full((2*h,2*w),np.nan); M[ok]=P; s=Strip(N); V=s.get(a,b,r0,r1,"core"); k=np.isfinite(V); Y,Z=(np.arange(2*h)+.5)/(2*h)*V.shape[0],(np.arange(2*w)+.5)/(2*w)*V.shape[1]; sg=V.shape[0]/(2*h)/2.355; z=ndi.gaussian_filter(np.where(k,V,0).astype("f4"),sg)/np.maximum(ndi.gaussian_filter(k.astype("f4"),sg),1e-3); z[~k]=np.nan; V=z[Y.astype(int)][:,Z.astype(int)]
m,n=np.isfinite(M),np.isfinite(V); both=m&n; print("both %.1f cm2, r %.3f"%(both.sum()*(cm/2)**2,np.corrcoef(ndi.gaussian_filter(np.where(m,M,0),2)[both],ndi.gaussian_filter(np.where(n,V,0),2)[both])[0,1]),"segments",used)
F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",26); B=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",28); D0=2*h+84; I=Image.new("L",(2*w,2*D0+34),255); D=ImageDraw.Draw(I)
for t,(v,s_) in enumerate(((M,f"The team's published ink maps on its own segments {', '.join(used)}, laid on our strip"),(V,"Ours: mean of Reader V3, Reader V4 and Studio on our strip"))):
    D.text((8,t*D0+6),s_,0,font=B); I.paste(Image.fromarray(np.ascontiguousarray(np.where(np.isfinite(v),255*(1-np.clip((np.nan_to_num(v)-.1)/.8,0,1)),190).astype("u1")[:,::-1])),(0,t*D0+80))
    for c in range(int(np.ceil(a*cm)),int(b*cm)+1): X_=2*w-1-(c/cm-a)*2; D.line((X_,t*D0+70,X_,t*D0+79),0,2); 24<X_<2*w-24 and D.text((X_,t*D0+42),f"{c}",0,font=F,anchor="ma")
D.text((8,2*D0+4),f"{J['scroll']}, centimetres from the core end of the strip. Answers of nets; mid grey: nothing there or not read. Theirs was read at 2.4 um a voxel, ours at 9.6 um.",0,font=F); I.save(O,quality=92); print(I.size)
