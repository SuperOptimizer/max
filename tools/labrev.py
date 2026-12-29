# labrev.py: crops of the label sets where arm C's net and the labels disagree most (docs: see README.txt beside the pictures). Laptop only
import os,subprocess,sys,numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,os.path.expanduser('~/ink/max/tools'))
from zr import read
D=np.dtype([("item","<i4"),("at","<i4",3),("h","<i4",(3,256))]); I=os.path.expanduser('~/ink/'); O=I+'labrev/'
def auc(p,n): p,n=p.astype(float),n.astype(float); return (p*(np.cumsum(n,-1)-n/2)).sum(-1)/np.maximum(p.sum(-1)*n.sum(-1),1)
IT=[l.rstrip('\n').split('\t') for l in open(I+'labrev.tsv',encoding='utf8')]; f=np.fromfile(I+'multi/rev-C/val-0.bin',D); g=np.fromfile(I+'multi/rev-p41/val-0.bin',D)
assert (f['at']==g['at']).all(); K=5; os.makedirs(O,exist_ok=True); T=open(O+'crops.tsv','w',encoding='utf8',newline='\n')
T.write('picture\tset\tcentre z\ty\tx (voxels of the scan level in the set\'s line)\tAUC arm C\tAUC p4-1 (never saw the labels)\tink voxels\tblank voxels of the face\tmean p on ink\tmean p on blank\n'); q=np.arange(256)/255
for i,r in enumerate(IT):
    m=f['item']==i; h=f['h'][m]; at=f['at'][m]; a=auc(h[:,0],h[:,1]); b=auc(g['h'][m][:,0],g['h'][m][:,1]); n1,n0=h[:,0].sum(1),h[:,1].sum(1); ok=(n1>=3000)&(n0>=3000)
    print(r[0],'crops',m.sum(),'judged',ok.sum(),'pooled C %.3f p4-1 %.3f'%(auc(h[:,0].sum(0),h[:,1].sum(0)),auc(g['h'][m][:,0].sum(0),g['h'][m][:,1].sum(0))),'per crop C quartiles',np.percentile(a[ok],[10,25,50,75,90]).round(3),'under .4:',(a[ok]<.4).mean().round(3),'under .5:',(a[ok]<.5).mean().round(3))
    seen=set(); k=0
    for j in np.argsort(np.where(ok,a,9)):
        if k==K or not ok[j]: break
        c=tuple(at[j]//512)
        if c in seen: continue
        seen.add(c); k+=1; nm=f'{r[0]}-{k}'; ce=at[j]+64; lo=ce-96
        ct=read(r[1],*lo,192,192,192); la=read(r[8].split(',')[0],*lo,192,192,192); z=O+nm+'.zarr'
        if not os.path.exists(z): subprocess.run([I+'max/out/infer.exe',I+'runs/arm-C/final.nwc',r[1],z,'--um',r[6],'--box',','.join(map(str,[*lo,192,192,192]))],check=True,stderr=subprocess.DEVNULL)
        p=read(z,*lo,192,192,192); ink,bl=la>127,la==1; ax=None
        # the axis along which the slice shows the sheet edge-on and one that lies along it: slices through the most ink on each axis
        v=p[ct>70]; l0,l1=np.percentile(v,50),max(np.percentile(v,99.5),np.percentile(v,50)+4); rows=[]
        for x in range(3):
            s=int(ink.sum(tuple(t for t in range(3) if t!=x)).argmax()); C,L,Q=(np.take(w,s,x) for w in (ct,la,p)); lo_,hi=np.percentile(ct[ct>0],[1,99.5]); G=np.clip((C-lo_)/(hi-lo_)*255,0,255).astype(np.uint8)
            G3=np.stack([G]*3,-1); W=G3.astype(float); W[L>127]=W[L>127]*.45+np.array([255,30,30])*.55; W[L==1]=W[L==1]*.55+np.array([40,90,255])*.45
            N=np.clip(255-(Q.astype(float)-l0)/(l1-l0)*255,0,255).astype(np.uint8); N[C==0]=128
            rows.append(np.concatenate([G3,np.full((192,3,3),255,np.uint8),W.astype(np.uint8),np.full((192,3,3),255,np.uint8),np.stack([N]*3,-1)],1))
        im=Image.fromarray(np.concatenate([np.concatenate([w,np.full((3,w.shape[1],3),255,np.uint8)]) for w in rows])).resize((582*2,585*2),Image.NEAREST)
        B=Image.new('RGB',(im.width,im.height+40),'white'); B.paste(im,(0,40)); ImageDraw.Draw(B).text((6,4),f'{r[0]}  centre z {ce[0]} y {ce[1]} x {ce[2]}  AUC C {a[j]:.2f}, p4-1 {b[j]:.2f}   left: scan   middle: labels (red ink, blue blank)   right: net (dark = ink, stretched {l0/255:.2f}..{l1/255:.2f})\nslices across z, y, x through the most labelled ink; 1.8 mm a side',fill='black'); B.save(O+nm+'.jpg',quality=88)
        T.write('\t'.join(map(str,[nm+'.jpg',r[0],*ce,round(float(a[j]),3),round(float(b[j]),3),n1[j],n0[j],round(float((h[j,0]*q).sum()/n1[j]),3),round(float((h[j,1]*q).sum()/n0[j]),3)]))+'\n')
