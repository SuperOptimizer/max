"""trio.py OUT CM0:CM1 TOP0:TOP1 NPZ_CM0: from clos.py's alone-*.npz: one place, each net by itself under the other and their mean, at 18.724 um"""
import sys,glob,numpy as np; from PIL import Image,ImageDraw,ImageFont
O,w,h,z=sys.argv[1:5]; a,b=map(float,w.split(":")); t,u=map(float,h.split(":")); px=18.724e-4; d=np.load(glob.glob(f"{O}/alone-{z}-*.npz")[0]); y=slice(int(t/px),int(u/px)); x=slice(int((a-float(z))/px),int((b-float(z))/px)); p=d["p"][:,y,x].astype("f4")/254; k=d["ok"][y,x]; R=[]; F=ImageFont.load_default(34)
for n,q in (("Reader V3 alone",p[0]),("Reader V4 alone",p[1]),("Studio alone",p[2]),("mean of the three",p.mean(0))):
    g=np.where(k,255*(1-np.clip((q-.1)/.8,0,1)),200).astype("u1")[:,::-1]; I=Image.new("L",(g.shape[1],g.shape[0]+50),255); I.paste(Image.fromarray(np.ascontiguousarray(g)),(0,50)); ImageDraw.Draw(I).text((8,6),f"{n}: answers of nets, not checked. {a:g} to {b:g} cm from the core (right to left), {t:g} to {u:g} cm below the strip's upper edge",fill=0,font=F); R.append(np.array(I))
Image.fromarray(np.concatenate(R)).save(f"{O}/trio-{a:g}-{b:g}cm.jpg",quality=86)
