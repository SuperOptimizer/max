"""topdraw.py PIC.npz OUT.jpg READERS_PREFIX TITLE=ANSWER.npy ..: a piece of a strip side by side (toppic.py, topread.sh): the mean of the three 2D readers (topreaders.py), then each net's own answer; one grey scale for all, stretch and sharpening none: p .1 and less white, .9 and more black; mid grey: not read. 18.7 um a pixel, a bar of 5 mm; z grows downwards"""
import sys,numpy as np
from PIL import Image,ImageDraw,ImageFont
Z=np.load(sys.argv[1]); H,W=Z["shape"]; at=Z["at"]; S=[]
def pic(v,ok): g=np.full(H*W,125,np.float32); g[at[ok]]=255-np.clip((v[ok]-.1)/.8,0,1)*235; return g.reshape(H,W).astype("u1")
R=np.stack([np.load(sys.argv[3]+"-"+n+".npy") for n in ("v3","v4","st")]).astype(float); S.append(("2D readers (mean of three)",pic((R-1).mean(0)/254,(R>0).all(0))))
for a in sys.argv[4:]: n,f=a.split("="); y=np.load(f).astype(float); S.append((n,pic((y-1)/254,y>0)))
F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",40); T=64; G=24; I=Image.new("L",(W*len(S)+G*(len(S)-1),H+T+50),255); D=ImageDraw.Draw(I)
for i,(n,g) in enumerate(S): x=i*(W+G); D.text((x+8,10),n,0,font=F); I.paste(Image.fromarray(g),(x,T))
b=round(5000/18.724); D.rectangle((8,H+T+18,8+b,H+T+26),0); D.text((b+24,H+T+2),"5 mm",0,font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",32)); I.save(sys.argv[2],quality=90); print(I.size)
