"""lookdraw.py OUT.jpg SCROLL COLUMN PTS.npz[,MORE.npz] y,x,h,w|whole NAME=TITLE ..: the held-out stretch of a column, readers and our nets beside each other (ptspic.py's pictures). Own grey levels: readers .25 to .75, ours .05 to .85. y x h w in half nodes"""
import sys,numpy as np; from PIL import Image,ImageDraw,ImageFont; from scipy import ndimage as nd
out,scroll,C,files,win=sys.argv[1:6]; Z={}
for f in files.split(","): Z.update(np.load(f))
J={"0211":{"4":0,"8":1},"1447":{"11":0,"39":1,"letters":0}}[scroll][C]; PX={"0211":37.45,"1447":34.56}[scroll]; T=Z[f"tea_{J}"]
y,x,h,w=(0,0,*T.shape) if win=="whole" else map(int,win.split(",")); k=1 if win=="whole" else 2; F=ImageFont.truetype("arial.ttf",22); P=[]
for a in sys.argv[6:]:
    n,t=a.split("=",1); lo,hi=(.25,.75) if n=="tea" else (.05,.85); v=Z[f"{n}_{J}"][y:y+h,x:x+w]; v=np.where((v>0)&(T[y:y+h,x:x+w]>0),(v.astype("f4")-1)/254,np.nan); e=np.isfinite(v); g=nd.gaussian_filter(e.astype("f4"),.7); s=nd.gaussian_filter(np.nan_to_num(v),.7)/np.maximum(g,1e-3); m=1-np.clip((s-lo)/(hi-lo),0,1); im=np.repeat(m[...,None],3,-1); im[~e]=(.78,.84,.90); p=Image.fromarray((im*255).astype("u1")[:,::-1]); P.append((t,p.resize((int(p.width*k),int(p.height*k)),Image.LANCZOS)))   # (mirrored as coldraw.py's: writing reads the right way round)
pw,ph=P[0][1].size; two=pw>900; nx=2 if two else len(P); ny=-(-len(P)//nx); I=Image.new("RGB",(nx*(pw+16)+16,ny*(ph+44)+44),"white"); D=ImageDraw.Draw(I)
for i,(t,p) in enumerate(P): X=16+(i%nx)*(pw+16); Y=(i//nx)*(ph+44); D.text((X,Y+8),t,fill="black",font=F); I.paste(p,(X,Y+38))
b=int(5000/PX*k); D.text((16,I.height-34),f"PHerc{scroll}, "+("a drawn place and 6 mm round it" if C=="letters" else f"held-out column {C}")+". Blue: no papyrus, dark patch or not read. Bar 5 mm",fill="black",font=F); D.line((I.width-16-b,I.height-20,I.width-16,I.height-20),fill="black",width=6); I.save(out,quality=88); print(I.size)
