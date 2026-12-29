"""grades.py ID OUT ROWS: the unwrap's grades in the overview's own layout and scale (whole8.py), to lay beside it: white trusted, light grey most likely, dark grey bridged (drawn between two known places, not read for ink); mid grey nothing"""
import sys,json,os,numpy as np; from PIL import Image,ImageDraw,ImageFont; sys.path[:0]=["strips"]
from whole8 import K,lies
if __name__=="__main__":
    N,O,R=sys.argv[1],sys.argv[2],int(sys.argv[3]); J=json.load(open(f"new/{N}/d/strip.json")); H,W=J["h"],J["w"]; f=8*J["um"]/9.362; h,w=int(H*f)//K+2,int(W*f)//K+2; G=np.memmap(f"new/{N}/s.g.u8","u1","r",shape=(H,W)); y=np.minimum(((np.arange(h)+.5)*K/f).astype(int),H-1); x=np.minimum(((np.arange(w)+.5)*K/f).astype(int),W-1); g=np.array(G[:,x])[y]
    for a,b in J.get("leave",[]): g[:,int(a*f/K):int(b*f/K)]=np.minimum(g[:,int(a*f/K):int(b*f/K)],1)
    v=np.array([200,90,225,255],"u1")[np.minimum(g,3)][:,::-1]; n=int(np.ceil(w/R)); pc=1/(K*9.362e-4); T=46; F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",26); B=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",26); I=Image.new("L",(n+20,R*(h+T)+10+40*("z_down" in J)),255); D=ImageDraw.Draw(I); "z_down" in J and D.text((10,R*(h+T)+8),lies(J,"core"),0,font=F)
    for r in range(R):
        q=v[:,r*n:(r+1)*n]; Y=r*(h+T)+T; I.paste(Image.fromarray(np.ascontiguousarray(q)),(10,Y))
        for k in range(0,int(w/pc)+1):
            x=(w-1-k*pc)-r*n
            if 0<=x<q.shape[1]:
                D.line((10+x,Y-(10 if k%5==0 else 5),10+x,Y-1),0,2)
                if k%5==0 and 14<x<n-30: D.text((10+x,Y-40),f"{k} cm" if k%25==0 else str(k),0,font=B if k%25==0 else F,anchor="ma")
    I.save(O,quality=88); print(I.size)
