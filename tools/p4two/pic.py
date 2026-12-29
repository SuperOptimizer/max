import numpy as np; from PIL import Image,ImageDraw,ImageFont,ImageFilter
Q=3; F=lambda n: ImageFont.load_default(n); N=[("s78","20260411134726: 2.4 um, 78 keV (trained on so far)"),("s137","20260323153942: 2.4 um, 137 keV"),("s1129","20260608103018: 1.129 um, 78 keV (read at 2.26)")]; out=[]
for f in ("pr","no"):
    z=np.load(f"w/{f}.npz"); ink=z["ink"].max(0); h,w=ink.shape; h,w=h//Q*Q,w//Q*Q; red=lambda a:a[:h,:w].reshape(h//Q,Q,w//Q,Q).mean((1,3)); m=red(ink.astype(float)); on=m>110; ed=on&~(np.roll(on,1,0)&np.roll(on,-1,0)&np.roll(on,1,1)&np.roll(on,-1,1)); rows=[[],[]]
    for k,t in N:
        a=red(z[k][8:17].astype(float).mean(0)); lo,hi=np.percentile(a,[1,99.5]); g=np.clip((a-lo)/(hi-lo),0,1)*255; rgb=np.repeat(g[...,None],3,2); o=rgb.copy(); s=np.clip(m/255,0,1)[...,None]*.55; o=o*(1-s)+np.array([255,60,20])*s; o[ed]=(255,210,0); rows[0].append(rgb); rows[1].append(o)
    for r in rows: out.append(np.concatenate([np.pad(x,((0,8),(0,8),(0,0)),constant_values=255) for x in r],1))
W=max(o.shape[1] for o in out); out=[np.pad(o,((0,0),(0,W-o.shape[1]),(0,0)),constant_values=255) for o in out]; im=Image.fromarray(np.concatenate([np.full((34,W,3),255.)]+out).astype(np.uint8)); d=ImageDraw.Draw(im); w=(np.load("w/pr.npz")["ink"].shape[2]//Q)+8
for i,(k,t) in enumerate(N): d.text((i*w+6,8),t,fill=(0,0,0),font=F(18))
d.line((14,im.height-20,14+1000/4.8/Q*2,im.height-20),fill=(0,0,0),width=4); d.text((14,im.height-44),"2 mm",fill=(0,0,0),font=F(18)); im.save("w/three.jpg",quality=88); print(im.size)
