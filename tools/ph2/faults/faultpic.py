"""faultpic.py OUT.jpg false|missed NET WINDOW..|top N: windows of faults.py as rows: the scan on the sheet, the three teachers, our two nets, the hand label (black ink, light blank, blue not known); the ground in question outlined. One sheet a window (the one with most of it), ruler 1 mm"""
import sys,glob,os,numpy as np
from PIL import Image,ImageDraw,ImageFont
O,kind,net=sys.argv[1:4]; W=sys.argv[4:]; F=ImageFont.truetype("arial.ttf",18)
def marks(z):
    v=z[net]; tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85); return ((v>=.5)&tb) if kind=="false" else ((v<.2)&ti)
if W[0]=="top":
    L=[]
    for f in sorted(glob.glob("pts/*.npz")):
        if f.endswith(".t.npz"): continue
        z=np.load(f); m=marks(z); L.append((float((z['mm'][m]**2).sum()),os.path.basename(f)[:-4]))
    L.sort(reverse=True); W=[]; c={}
    for a,k in L:
        s=k.rsplit(".",1)[0].split(".")[0]
        if c.get(s,0)<2 and len(W)<int(sys.argv[5]): W.append(k); c[s]=c.get(s,0)+1
R=[]; S=300
for k in W:
    z=np.load(f"pts/{k}.npz"); m=marks(z); sh=max(np.unique(z['sheet']),key=lambda s:m[z['sheet']==s].sum()); q=z['sheet']==sh; ij=z['ij'][q].astype(int); mm=float(z['mm'][q][0]); o=ij.min(0); n=ij.max(0)-o+1; g=max(1,int(round(S/(2.0/mm)))); P=[]
    def ras(v,fill):
        a=np.full(n,fill,np.float32); a[tuple((ij-o).T)]=v; return a
    M=ras(m[q].astype(np.float32),0)>0; K=ras(np.ones(q.sum()),0)>0; ed=lambda a:a&~(np.roll(a,1,0)&np.roll(a,-1,0)&np.roll(a,1,1)&np.roll(a,-1,1))
    for t in ("ct","v3","v4","st","n24","n96","hand"):
        v=z[t][q].astype(np.float32)
        if t=="ct": lo,hi=np.percentile(v,(2,98)); v=np.clip((v-lo)/max(hi-lo,1),0,1)*255
        elif t=="hand": v=np.where(v==2,0,np.where(v==1,235,120))
        else: v=255*(1-np.nan_to_num(v,nan=.5))
        a=np.kron(ras(v,200),np.ones((g,g))); I=np.stack([a]*3,-1); k0=np.kron(K,np.ones((g,g)))>0; I[~k0]=(205,215,230); e=ed(np.kron(M,np.ones((g,g)))>0); I[e]=(220,30,30); I=I[:S,:S]; c=np.full((S,S,3),(205,215,230),float); c[:I.shape[0],:I.shape[1]]=I; P.append(c)
    row=Image.fromarray(np.concatenate([np.pad(p,((0,4),(0,4),(0,0)),constant_values=255) for p in P],1).astype(np.uint8)); D=ImageDraw.Draw(row); D.line([(8,S-10),(8+int(g/mm),S-10)],fill=(20,20,200),width=4); D.text((8,4),f"{k}  s{sh:03d}",font=F,fill=(200,0,0)); R.append(np.array(row)); print(k,sh,"%.2f mm2"%float((z['mm'][m]**2).sum()),flush=True)
w=R[0].shape[1]; h=Image.new("RGB",(w,30),"white"); D=ImageDraw.Draw(h); [D.text((8+i*(S+4),4),t,font=F,fill=(0,0,0)) for i,t in enumerate(("scan","V3","V4","Studio","our 2.4 um net","our 9.6 um net","hand label"))]
Image.fromarray(np.concatenate([np.array(h),*R])).save(O,quality=88); print(O,w,30+len(R)*(S+4))
