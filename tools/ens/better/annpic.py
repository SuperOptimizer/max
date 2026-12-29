"""annpic.py OUT.jpg TITLE=FILE.npz:KEY ..: a drawn place on PHerc1447 (pann.npz) as every net draws them, the readers' mean first (tea_0 of the first file), core side as it is read (mirrored), 2 points a node; nets as logits (.02 to .7). ZOOM (2). Another judge's grid: PART 0|1 (which of the file's pictures), PX (mm a node), NOTE (the line below), MIRROR 0"""
import sys,os,numpy as np; from PIL import Image,ImageDraw,ImageFont; from scipy import ndimage as nd
PX=float(os.environ.get("PX","34.56e-3")); n=os.environ.get("PART","0"); mi=-1 if os.environ.get("MIRROR","1")=="1" else 1; k=int(os.environ.get("ZOOM","2")); nc=int(os.environ.get("COLS","2")); f=lambda v: np.where(v>0,(v.astype("f4")-1)/254,np.nan)
def sm(v,s): e=np.isfinite(v); w=nd.gaussian_filter(e.astype("f4"),s); return np.where(e,nd.gaussian_filter(np.where(e,v,0),s)/np.maximum(w,1e-3),np.nan)
def pic(v,lo,hi,s): e=np.isfinite(v); g=1-np.clip((np.nan_to_num(sm(v,s))-lo)/(hi-lo),0,1); im=np.repeat(g[...,None],3,-1); im[~e]=(.78,.84,.90); return Image.fromarray((im[:,::mi]*255).astype("u1"))
lg=lambda p: np.log(np.clip(p,.004,.996)/(1-np.clip(p,.004,.996))); P=[]
for i,a in enumerate(sys.argv[2:]):
    t,q=a.split("=",1); q,key=q.rsplit(":",1); z=np.load(q)
    if not i: P.append(("2D readers, mean of three",pic(f(z["tea_"+n]),.25,.75,.8)))
    P.append((t,pic(lg(f(z[key+"_"+n])),-3.9,.8,1.5)))
w,h=P[0][1].size; w*=k; h*=k; nr=-(-len(P)//nc); F=ImageFont.truetype("arial.ttf",26); I=Image.new("RGB",(nc*(w+16)+16,nr*(h+44)+44),"white"); D=ImageDraw.Draw(I)
for j,(t,p) in enumerate(P): x=16+j%nc*(w+16); y=j//nc*(h+44); D.text((x,y+8),t,fill="black",font=F); I.paste(p.resize((w,h),Image.BICUBIC),(x,y+42))
b=int(5/PX*k); D.text((16,I.height-38),os.environ.get("NOTE","PHerc1447, a drawn place.")+" Blue: no papyrus or not read. Bar 5 mm",fill="black",font=F); D.line((I.width-16-b,I.height-20,I.width-16,I.height-20),fill="black",width=6); I.save(sys.argv[1],quality=88); print(I.size)
