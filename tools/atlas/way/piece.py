"""piece.py ID OUT CM0:CM1[,CM0:CM1..] [W 1900]: stretches of the strip from the overview's sums (169 um a pixel) one under the other, as a reader sees the core side, with a line every cm and the rows' numbers at the left"""
import sys,os,json,numpy as np; from PIL import Image,ImageDraw,ImageFont
N,O,L=sys.argv[1:4]; f=next(f for f in (f"strips/{N}/overview.npz",f"strips/{N}/whole-core.jpg.npz") if os.path.exists(f)); Z=np.load(f); S,C=Z["S"],Z["C"]; pc=1/(18*9.362e-4); um=json.load(open(f"new/{N}/d/strip.json"))["um"]; F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22); G=[]
for q in L.split(","):
    a,b=map(float,q.split(":")); x0,x1=max(0,int(a*pc)),min(S.shape[1],int(b*pc)); c=C[:,x0:x1]; v=S[:,x0:x1]/np.maximum(c,1); g=np.where(c>81,255*(1-np.clip((v-.1)/.8,0,1)),200).astype("u1")[:,::-1]; I=Image.new("L",(g.shape[1]+60,g.shape[0]+30),255); I.paste(Image.fromarray(np.ascontiguousarray(g)),(60,30)); D=ImageDraw.Draw(I)
    for k in range(int(np.ceil(a)),int(b)+1): x=60+(x1-1-k*pc); D.line((x,24,x,30),0,2); D.text((x,2),str(k),0,font=F,anchor="ma")
    for r in range(0,int(g.shape[0]*18*9.362/8/um),200): D.text((2,30+r*8*um/18/9.362-10),str(r),0,font=F)
    G.append(I)
J=Image.new("L",(max(i.width for i in G),sum(i.height for i in G)),255); y=0
for i in G: J.paste(i,(0,y)); y+=i.height
J.save(O); print(J.size)
