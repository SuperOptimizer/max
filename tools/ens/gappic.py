"""gappic.py OUT.png PLACE..: a row a place (its number in val.lst): the scan on the labelled face (a second-order surface through the labels), the label (red Warner-Bodill, yellow Chen, green de Meij, blue blank), the 9.6 um net, the 2.4 um net (each by its rank among all blank papyrus: 0 to 1), over 2.3 mm"""
import sys,json,numpy as np; sys.path.insert(0,"/root/maxg/tools"); sys.path.insert(0,"/root/maxg/tools/ph1"); from unseen import place; from zr import read; from scipy.ndimage import map_coordinates as mc; from PIL import Image,ImageDraw
L=open("/root/ph2/run/val.lst").read().splitlines(); z=np.load("cells.npz"); C0,V0=z["C"],z["V"]; bl=(C0==4)|(C0==5); R=[np.cumsum(np.bincount(V0[bl,i],minlength=256))/bl.sum() for i in (0,1)]; K={}; k_=[]
for l in L: s=l.split()[4]; k=K.get(s,0); K[s]=k+1; k_.append(k)
rows=[]
for n in map(int,sys.argv[2:]):
    l=L[n]; ct,lab,at,p,c,A=place(l,0); s=ct.rstrip("/").removesuffix("/0").split("/")[-1]; W=[np.fromfile(f"{d}/{s}/{k_[n]}.0.0.u8",np.uint8).reshape((256,)*3) for d in ("now","a02")]
    lo=at+int(c[0])-2; w=int(c[-1]-c[0])+6; scan=read(ct,*map(int,lo),w,w,w); st=c[1]-c[0]
    # cells of labels in the window's grid
    q=z["n"]==n; ce=z["cell"][q]; cl=C0[q]; u=np.stack(np.unravel_index(ce,(192,)*3),-1)+32; m=cl<7; u=u[m]; cl=cl[m]
    # one sheet only: the largest group of labelled cells
    from scipy.ndimage import label as lb
    g=np.zeros((256,)*3,bool); g[tuple(u.T)]=1; from scipy.ndimage import binary_dilation as bd
    r,_=lb(bd(g,iterations=3)); t=r[tuple(u.T)]; b=np.bincount(t[cl<3] if (cl<3).any() else t).argmax(); u=u[t==b]; cl=cl[t==b]; o=u.mean(0); e=np.linalg.svd((u-o)[::max(1,len(u)//20000)].astype(float),full_matrices=False)[2]; f=(u-o)@e.T
    F=lambda x,y: np.stack([np.ones_like(x),x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3],-1); k=np.linalg.lstsq(F(f[:,0]/100,f[:,1]/100),f[:,2],rcond=None)[0]; g=np.arange(-120,120,.5); X,Y=np.meshgrid(g,g,indexing="ij"); H=F(X/100,Y/100)@k; far=np.zeros(X.shape,bool)
    P=lambda h: (o[:,None,None]+e[0][:,None,None]*X+e[1][:,None,None]*Y+e[2][:,None,None]*(H+h))
    cs=np.mean([mc(scan.astype(np.float32),P(h)*st+(c[0]-int(c[0]))+2,order=1,cval=0) for h in (-1,0,1)],0); a,bb=np.percentile(cs[cs>0],(1,99)) if (cs>0).any() else (0,1); G=lambda v: np.repeat(np.clip(v*255,0,255).astype(np.uint8)[...,None],3,-1)
    lm=np.zeros((256,)*3,np.uint8); lm[tuple(u.T)]=cl+1; li=np.max([mc(lm,P(h),order=0,cval=0) for h in (-3,-2,-1,0,1,2,3)],0); col=np.array([[25,25,25],[230,60,50],[240,210,50],[70,200,90],[230,60,50],[50,90,190],[50,90,190],[50,90,190]],np.uint8)[li]
    nt=[]
    for i in (0,1): v=np.max([mc(W[i],P(h),order=1,cval=0) for h in (-2,0,2)],0); nt.append(G(R[i][v]**3))
    im=np.concatenate([np.concatenate([x,np.full((480,6,3),255,np.uint8)],1) for x in (G((cs-a)/(bb-a)),col,nt[0],nt[1])],1); im=Image.fromarray(im); ImageDraw.Draw(im).text((6,6),f"place {n} at {tuple(int(x) for x in at)}  ink cells WB {int((cl==0).sum())} Chen {int((cl==1).sum())} deMeij {int((cl==2).sum())} blank {int((cl==4).sum()+(cl==5).sum())}  rest of the surface's fit {np.std(f[:,2]-F(f[:,0]/100,f[:,1]/100)@k):.1f} cells",fill=(255,80,255)); rows.append(np.concatenate([np.asarray(im),np.full((6,im.size[0],3),255,np.uint8)],0))
Image.fromarray(np.concatenate(rows,0)).save(sys.argv[1]); print(sys.argv[1],len(rows))
