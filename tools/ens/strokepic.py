"""strokepic.py OUT.jpg MODE UM PIC.npz TARGET_KEY TITLE=KEY|FILE.npz@KEY ..   (ptspic.py's pictures; UM the size of a pixel, 34.56 say)
strokepic.py OUT.jpg MODE UM PTS.npz READERS_PREFIX TITLE=OUT.npy ..      (toppic.py's piece, topread.sh's answers; a pixel of 2 voxels)
The 2D readers' mean and nets beside each other, turned so that writing reads the right way round (the strips run mirrored). MODE plain: one grey scale, p .1 white, .9 black; greys: each net's own greys given the readers' distribution by rank; cut: the same share marked in every panel, that of the readers over the middle of their levels (.518). Nothing sharpened"""
import sys,numpy as np
from PIL import Image,ImageDraw,ImageFont
out,mode,um,src,key=sys.argv[1:6]; um=float(um); Z=np.load(src); N=[a.rsplit("=",1) for a in sys.argv[6:]]
if "at" in Z.files:
    H,W=Z["shape"]; g=lambda v: (lambda o: (o.__setitem__(Z["at"],v),o.reshape(H,W))[1])(np.zeros(H*W,"f4")); R=np.stack([np.load(f"{key}-{n}.npy") for n in ("v3","v4","st")]).astype("f4"); T=g(np.where((R>0).all(0),R.mean(0),0)); Y=[g(np.load(f).astype("f4")) for _,f in N]
else: T=Z[key].astype("f4"); Y=[(np.load(k.rsplit("@",1)[0])[k.rsplit("@",1)[1]] if "@" in k else Z[k]).astype("f4") for _,k in N]
c=(T>0).mean(0)>.05; r=(T>0).mean(1)>.05; s=np.ix_(np.arange(*(lambda i:(i[0],i[-1]+1))(np.flatnonzero(r))),np.arange(*(lambda i:(i[0],i[-1]+1))(np.flatnonzero(c)))); T=T[s]; Y=[y[s] for y in Y]; M=np.all([v>0 for v in [T]+Y],0); t=(T-1)/254; sh=(t[M]>.518).mean()
def rank(y,q): o=np.argsort(y,kind="stable"); r=np.empty(len(y)); r[o]=np.sort(q); u,i=np.unique(y,return_inverse=True); return (np.bincount(i,r)/np.bincount(i))[i]
def pan(v):
    m=M if mode!="plain" else v>0; p=(v-1)/254; g=np.full(T.shape,150.)
    if mode=="cut": k=v+np.random.default_rng(0).random(v.shape)*.01; g[M]=np.where(k[M]>np.quantile(k[M],1-sh),20,245)
    else:
        if mode=="greys": z=np.zeros_like(p); z[M]=rank(v[M],t[M]); p=z
        g[m]=255-np.clip((p[m]-.1)/.8,0,1)*235
    return Image.fromarray(g[:,::-1].astype("u1"))
P=[("2D readers (mean of three)",pan(T))]+[(n,pan(y)) for (n,_),y in zip(N,Y)]; H,W=T.shape; nx=2 if len(P)==4 else len(P); ny=-(-len(P)//nx); A="C:/Windows/Fonts/arial.ttf"; F,f=(ImageFont.truetype(A,s) for s in (40,32)); I=Image.new("L",(nx*W+24*(nx-1),ny*(H+74)+44),255); D=ImageDraw.Draw(I)
for i,(n,p) in enumerate(P): x,y=(i%nx)*(W+24),(i//nx)*(H+74); D.text((x+8,y+10),n,0,font=F); I.paste(p,(x,y+64))
b=round(5000/um); y=I.height-28; D.rectangle((8,y,8+b,y+8),0); D.text((b+24,y-16),"5 mm."+("  The same share marked in every panel, %.0f %%."%(100*sh) if mode=="cut" else "  Every net's greys given the readers' distribution." if mode=="greys" else ""),0,font=f); I.save(out,quality=90); print(out,I.size,"share %.3f"%sh)
