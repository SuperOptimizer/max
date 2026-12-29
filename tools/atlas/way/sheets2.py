"""sheets2.py ID [N,N]: one sheet a column (strips/ID/columns.tsv, clear and parts) at full resolution, the mean and each net alone, as a reader sees the side that faces the core: strips/ID/columns/column-NN/{mean,reader-v3,reader-v4,studio}.jpg. No letters named"""
import sys; sys.path.insert(0,"strips"); from win import *; from PIL import Image,ImageDraw,ImageFont
Image.MAX_IMAGE_PIXELS=None; N=sys.argv[1]; J=json.load(open(f"new/{N}/d/strip.json")); CM=8e-4*J["um"]; HH=J["h"]; NC=len(open(f"strips/{N}/columns.tsv").read().split("\n"))-2; F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",90); f=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",64); s=Strip(N); want=[int(v) for v in sys.argv[2].split(",")] if len(sys.argv)>2 else None; U=np.load(f"strips/{N}/geo/turns.npy")
NM={"mean":("v3","v4","st"),"reader-v3":("v3",),"reader-v4":("v4",),"studio":("st",)}
for l in open(f"strips/{N}/columns.tsv").read().split("\n")[1:-1]:
    t=l.split("\t"); n=int(t[0]); c0,c1,r0,r1=(int(v) for v in t[3:7])
    if want and n not in want or t[7]=="weak": continue
    c0-=80; c1+=80; r0,r1=max(r0-120,0),min(r1+230,HH); o=f"strips/{N}/columns/column-{n:02d}"; os.makedirs(o,exist_ok=True); P={k:[] for k in ("v3","v4","st")}
    for c in range(c0,c1,300):
        for k in P: P[k].append(s.get(c,min(c+300,c1),r0,r1,"core",(k,)))
    P={k:np.concatenate(v,1)[:,::-1] for k,v in P.items()}
    for m,nets in NM.items():
        v=np.mean([P[k] for k in nets],0); g=np.where(np.isfinite(v),np.rint(255*(1-np.clip((np.nan_to_num(v)-.1)/.8,0,1))),128).astype("u1"); h,w=g.shape; T=420; I=Image.new("L",(w,h+T+160),255); I.paste(Image.fromarray(g),(0,T)); D=ImageDraw.Draw(I)
        D.text((40,20),f"{J['scroll']}, column {n} ({t[7]}), {t[2]} to {t[1]} cm from the core",0,font=F); D.text((40,130),("Mean of Reader V3, Reader V4 and Studio" if m=="mean" else {"reader-v3":"Reader V3 alone","reader-v4":"Reader V4 alone","studio":"Studio alone"}[m])+": answers of nets, not checked ink. Dark: ink; mid grey: not read",0,font=f)
        D.text((40,215),f"Strip max-unroll-20261227-vctomo, side facing the core, turn {U[c0]:.1f} to {U[c1]:.1f}, rows {r0} to {r1}, z {"grows" if J.get("z_down",True) else "falls"} downwards. 9.362 um a pixel; ticks: 1 cm",0,font=f)
        for k in range(int(np.ceil(c0*CM)),int(c1*CM)+1):
            x=w-(k/CM-c0)*s.f; [D.line((x,a,x,b),0,8) for a,b in ((T-45,T),(T+h,T+h+45))]
            if 160<x<w-160: D.text((x,T-120),f"{k} cm",0,font=f,anchor="ma"); D.text((x,T+h+55),f"{k} cm",0,font=f,anchor="ma")
        I.save(f"{o}/{m}.jpg",quality=88)
    print("column",n,I.size,flush=True)
