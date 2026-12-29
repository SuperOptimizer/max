"""ovcrop.py ID [LINECM]: strips/ID/overview-send.jpg once more from overview.npz, without the rows and columns in which nothing was read (a reserved part fills only half the height of its strip); lines of LINECM (115) cm, the outer end at the top left, centimetres from the core; no side over 7,800 pixels"""
import sys,json,numpy as np; from PIL import Image,ImageDraw,ImageFont; sys.path[:0]=["strips"]
from whole8 import K,lies
i=sys.argv[1]; L=float(sys.argv[2]) if len(sys.argv)>2 else 115.; J=json.load(open(f"new/{i}/d/strip.json")); z=np.load(f"strips/{i}/overview.npz"); S,C=z["S"],z["C"]; ok=C>K*K/4; r=np.flatnonzero(ok.sum(1)>20); r0,r1=max(0,r[0]-15),min(len(ok),r[-1]+15); q=np.flatnonzero(ok.sum(0)>8); w=min(ok.shape[1],q[-1]+30)
S,C=S[r0:r1,:w],C[r0:r1,:w]; V=S/np.maximum(C,1); g=np.where(C>K*K/4,255*(1-np.clip((V-.1)/.8,0,1)),200).astype("u1")[:,::-1]; pc=1/(K*9.362e-4); n=int(L*pc); R=-(-w//n); h=r1-r0; T=46; F=ImageFont.load_default(26)
I=Image.new("L",(n+20,R*(h+T)+50),255); D=ImageDraw.Draw(I); D.text((10,R*(h+T)+8),lies(J,"core")+" Rows and columns without an answer are cut off.",0,font=F)
for k in range(R):
    a=g[:,k*n:(k+1)*n]; Y=k*(h+T)+T; I.paste(Image.fromarray(np.ascontiguousarray(a)),(10,Y))
    for c in range(int(w/pc)+1):
        x=w-1-c*pc-k*n
        if 0<=x<a.shape[1]:
            D.line((10+x,Y-(10 if c%5==0 else 5),10+x,Y-1),0,2)
            if c%5==0 and 14<x<n-30: D.text((10+x,Y-40),f"{c} cm" if c%25==0 else str(c),0,font=F,anchor="ma")
s=min(1,7800/max(I.size)); I=I.resize((int(I.width*s),int(I.height*s)),Image.LANCZOS) if s<1 else I; I.save(f"strips/{i}/overview-send.jpg",quality=90); print(I.size,"rows",r0,r1,"of",len(ok),"; to",round(w/pc),"cm")
