"""sheet.py JOB.json: a strip's surface before and after a repair, one JPEG a window of 3 x 3 cm (under 2 MB): the scan on the surface, two cuts across the sheets with every turn that runs there, the surface's relief.
JOB: scroll, um, surfaces [[name, O, rows, columns]] (strips as src/mend.c reads them, the same papyrus so many rows and columns further on than in the first; two or three), middle (of the rays to the face, voxels: tight.py), low (tight.LOW), ct (the scan), centre, deep, mend (the program), sense, out, note, c0 (the first surface's columns begin here in the whole strip), windows [[file, title, row, column]]; known: 1 where only ground of grade 2 and 3 is shown"""
import sys,os,json,subprocess,numpy as np
J=json.load(open(sys.argv[1])); H0=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H0,H0+"/../.."]
from scipy import ndimage as ndi
from PIL import Image,ImageDraw,ImageFont
import tight as T
from zr import read
NM,SRC=[v[0] for v in J["surfaces"]],[v[1] for v in J["surfaces"]]; OFF=[(int(v[2]),int(v[3])) if len(v)>3 else (0,0) for v in J["surfaces"]]; X=[np.memmap(o+".xyz.f4","f4","r",shape=(*(int(v) for v in open(o+".txt").read().split()[:2]),3)) for o in SRC]; X=[np.where(np.fromfile(o+".g.u8","u1").reshape(x.shape[:2])[...,None]>1,x,np.nan).astype("f4") for o,x in zip(SRC,X)] if J.get("known") else X; UM=J["um"]; T.LOW=J["low"]; MM=1000/UM; N=round(30*MM/8); OUT=J["out"]; CT=J["ct"]; os.makedirs(OUT,exist_ok=True); DEEP=J["deep"]
F=lambda s,b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"%("-Bold" if b else ""),s)
M=J["middle"]; c0=np.loadtxt(J["centre"]); c0=c0[np.argsort(c0[:,0])]; CO=[(0,120,255),(255,120,0)] if len(SRC)<3 else [(0,120,255),(0,170,80),(255,120,0)]; E_={**os.environ,"MEND_SENSE":str(J["sense"]),"MEND_GB":"2"}
def soft(x,k):
    m=np.isfinite(x[...,0]).astype("f8"); g=np.maximum(ndi.gaussian_filter(m,k,mode="nearest"),1e-3); s=np.stack([ndi.gaussian_filter(np.nan_to_num(x[...,i]),k,mode="nearest")/g for i in range(3)],-1); n=np.cross(np.gradient(s,axis=0),np.gradient(s,axis=1)); return s,n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
def win(R0,C0,p=20):
    P,W=[],[]
    for i,x in enumerate(X):
        r,c=R0+OFF[i][0],C0+OFF[i][1]; o=f"{OUT}/w{i}-{r}-{c}"; a,b=max(r-p,0),max(c-p,0); q=np.ascontiguousarray(x[a:r+N+p,b:c+N+p]); q.tofile(o+".xyz.f4"); np.full(q.shape[:2],3,"u1").tofile(o+".g.u8"); open(o+".txt","w").write("%d %d 0 0 4.0\n"%q.shape[:2]); subprocess.run([J["mend"],"flat",o,CT,o,"8"],check=True,env=E_,stdout=subprocess.DEVNULL); subprocess.run([J["mend"],"tight",o,CT,o+".f4","8","6","1"],check=True,env=E_,stdout=subprocess.DEVNULL)
        g=np.fromfile(o+".0","u1").reshape(8*q.shape[0],8*q.shape[1])[8*(r-a):,8*(c-b):][:8*N,:8*N]; P.append(np.pad(g,((0,8*N-g.shape[0]),(0,8*N-g.shape[1])))); t=T.load(o+".f4"); k=(t[:,0]>=r-a)&(t[:,0]<r-a+N)&(t[:,1]>=c-b)&(t[:,1]<c-b+N); f=T.face(t[k,5:]); f=f[np.isfinite(f)]; W.append(((abs(f-M)<=1).mean(),len(f),k.sum())); [os.remove(o+e) for e in(".xyz.f4",".g.u8",".txt",".0",".1",".2",".3",".4",".f4")]
    return P,W
def cut(R,C,z,wide=4.,tall=2.):   # through a node of the last surface
    R,C=R+OFF[-1][0],C+OFF[-1][1]; a,b=max(R-60,0),max(C-60,0); x=2*np.asarray(X[-1][a:R+61,b:C+61]).astype("f8")-.5; s,n=soft(x,2); p=s[R-a,C-b]; z0=p[0]; m=n[R-a,C-b]*[0,1,1]; m/=np.linalg.norm(m); mid=np.array([0,np.interp(z0,c0[:,0],c0[:,1]),np.interp(z0,c0[:,0],c0[:,2])]); m*=np.sign(((p-mid)*m).sum()); t=np.array([0,-m[2],m[1]]); u=np.gradient(s,axis=1)[R-a,C-b]; t*=np.sign((u*t).sum()) or 1
    W,H=int(wide*MM*z),int(tall*MM*z); A=(np.arange(W)-W/2)/z; B=-(np.arange(H)-H/2)/z; q=p[None,None]+A[None,:,None]*t+B[:,None,None]*m; lo=np.floor(q.reshape(-1,3).min(0)).astype(int)-2; hi=np.ceil(q.reshape(-1,3).max(0)).astype(int)+3; lo[0]=int(np.floor(z0))-1; hi[0]=lo[0]+4; V=read(CT,*map(int,lo),*map(int,hi-lo)).astype("f4"); im=ndi.map_coordinates(V,[(q[...,k]-lo[k]).ravel() for k in range(3)],order=1).reshape(H,W); L=[]
    for y in X:
        O=[]
        for k in range(0,y.shape[1],2000):
            v0=2*np.asarray(y[::16,k:k+2001:8]).astype("f8")-.5; r=v0-p
            if not ((abs((r*t).sum(-1))<wide*MM/2+120)&(abs((r*m).sum(-1))<tall*MM/2+120)&(abs(r[...,0])<200)).any(): continue
            v=2*np.asarray(y[:,k:k+2001]).astype("f8")-.5; r=v-p; near=(abs((r*t).sum(-1))<wide*MM/2+30)&(abs((r*m).sum(-1))<tall*MM/2+30); e=v[...,0]-z0; s1=(e[:-1]*e[1:]<=0)&(near[:-1]|near[1:])
            for j in np.unique(np.nonzero(s1)[1]):
                for i in np.nonzero(s1[:,j])[0][:3]: f=e[i,j]/(e[i,j]-e[i+1,j]) if e[i,j]!=e[i+1,j] else 0; o=v[i,j]*(1-f)+v[i+1,j]*f-p; O.append((k+j,(o*t).sum()*z+W/2,H/2-(o*m).sum()*z))
        L.append(sorted(set(O)))
    return im,L
def page(name,title,r,c):
    P,sh=win(r,c); k=np.all([p>0 for p in P],0); lo,hi=np.percentile(np.concatenate([p[k] for p in P]),[.5,99.5]); W=1300 if len(P)<3 else 1040; sc=W/P[0].shape[1]; Hs=round(P[0].shape[0]*sc); PAD=18; im=Image.new("RGB",(len(P)*W+(len(P)+1)*PAD,6000),"white"); D=ImageDraw.Draw(im); y=14
    x=[2*np.asarray(q[r+u:r+u+N,c+v:c+v+N]).astype("f8") for q,(u,v) in zip(X,OFF)]; mv=np.sqrt(((x[-1]-x[-2])**2).sum(-1)); D.text((PAD,y),title,fill="black",font=F(36,True)); y+=48; a,b=sh[0],sh[-1]; A=lambda v:100*float(v)
    D.text((PAD,y),"%s, rows %d to %d, columns %d to %d (%.1f cm from the core). %s"%(J["scroll"],r,r+N,c+J.get("c0",0),c+J.get("c0",0)+N,(c+J.get("c0",0)+N/2)*8*UM*1e-4,J["note"]),fill="black",font=F(22)); y+=31
    D.text((PAD,y),"Within 1 voxel (%.0f um) of the written face: "%UM+", ".join("%.0f %% %s"%(A(q[0]),n) for q,n in zip(sh,NM))+" (%d to %d places measured)."%(min(q[1] for q in sh),max(q[1] for q in sh)),fill=(160,0,0) if b[0]<a[0] else "black",font=F(22,True)); y+=31; g0,g1=np.isfinite(x[0][...,0]),np.isfinite(x[-1][...,0]); both=np.isfinite(mv)
    D.text((PAD,y),"The last step moved more than 1 voxel: %.0f %% of the window, by more than 4: %.0f %%. Taken out: %.1f %%. White: no surface%s."%(A((mv[both]>1).mean()),A((mv[both]>4).mean()),A((g0&~g1).mean()),", or none we stand by" if J.get("known") else ""),fill="black",font=F(22)); y+=42
    for i,n in enumerate(NM): D.text((PAD+i*(W+PAD),y),n,fill=CO[i],font=F(32,True))
    y+=42; sm=ndi.uniform_filter(np.where(both,np.minimum(mv,40),0),(9,41)); sm[:20]=0; sm[-20:]=0; sm[:,:30]=0; sm[:,-30:]=0; top=np.unravel_index(np.argmax(sm),sm.shape); g=np.argwhere(g1); mid=g[np.argmin(((g-N/2)**2).sum(1))]; C=[tuple(mid),top]; hw=2*MM/8
    for i,p in enumerate(P):
        v=np.clip((p.astype("f4")-lo)/(hi-lo),0,1)*255; v[p==0]=255; q=Image.fromarray(v.astype("u1")).resize((W,Hs),Image.LANCZOS); X0=PAD+i*(W+PAD); im.paste(q.convert("RGB"),(X0,y))
        for j,(rr,e) in enumerate(C): yy=y+rr*8*sc; x1,x2=X0+max(e-hw,0)*8*sc,X0+min(e+hw,N)*8*sc; D.line([(x1,yy),(x2,yy)],fill=(255,220,0),width=3); D.text((min(x2+6,X0+W-30),yy-16),"AB"[j],fill=(255,220,0),font=F(28,True),stroke_width=2,stroke_fill="black")
        D.rectangle([X0+20,y+Hs-34,X0+20+5*MM*sc,y+Hs-26],fill="white",outline="black"); D.text((X0+20,y+Hs-70),"5 mm",fill="white",font=F(24,True),stroke_width=2,stroke_fill="black")
    y+=Hs+16; z=W/(4*MM)
    for j,(rr,e) in enumerate(C):
        ct,ln=cut(r+int(rr),c+int(e),z); lo2,hi2=np.percentile(ct,[1,99.7]); v=(np.clip((ct-lo2)/(hi2-lo2),0,1)*255).astype("u1"); D.text((PAD,y),("Cut A across the sheets, through the middle of the window." if j==0 else "Cut B, where the surface moved most in this window.")+" A slice of the scan, 4 x 2 mm, the core of the scroll is below. The written face is the lower edge of each sheet.",fill="black",font=F(21)); y+=27; D.text((PAD,y),"The line, every turn of the surface that runs here, is to run %d dots inside that edge."%max(1,round(DEEP*z)),fill="black",font=F(21)); y+=32
        for i in range(len(P)):
            q=Image.fromarray(v).convert("RGB"); E=ImageDraw.Draw(q); last=None
            for o in ln[i]:
                if last and o[0]-last[0]<=2 and abs(o[1]-last[1])<60 and abs(o[2]-last[2])<60: E.line([last[1:],o[1:]],fill=CO[i],width=3)
                last=o
            E.rectangle([20,q.height-30,20+.5*MM*z,q.height-24],fill="white"); E.text((20,q.height-60),"0.5 mm",fill="white",font=F(22,True),stroke_width=2,stroke_fill="black"); im.paste(q,(PAD+i*(W+PAD),y))
        y+=len(v)+16
    s,n=soft(np.where(np.isfinite(x[-1]),x[-1],x[0]),12); D.text((PAD,y),"Relief of the surface alone, light from the upper left. Sharp edges are steps in the surface, not papyrus. ",fill="black",font=F(21)); y+=32
    for i,q in enumerate(x):
        e=((q-s)*n).sum(-1); gy,gx=np.gradient(e); v=np.where(np.isfinite(gy+gx),np.clip(128-26*(np.nan_to_num(gy+gx)),0,255),255).astype("u1"); v=Image.fromarray(v).resize((W,W),Image.BICUBIC); im.paste(v.convert("RGB"),(PAD+i*(W+PAD),y))
    y+=W+PAD; im=im.crop((0,0,im.width,y)); f=f"{OUT}/{name}.jpg"; ql=82; wd=im.width; im.save(f,quality=ql)
    while os.path.getsize(f)>1.95e6:
        if ql>66: ql-=8; im.save(f,quality=ql)
        else: wd=int(wd*.93); im.resize((wd,im.height*wd//im.width),Image.LANCZOS).save(f,quality=ql)
    print(name,"row",r,"column",c,"within 1: %.3f -> %.3f (%d, %d rays)"%(a[0],b[0],a[1],b[1]),"moved >1 %.2f >4 %.2f, out %.3f"%((mv[both]>1).mean(),(mv[both]>4).mean(),(g0&~g1).mean()),Image.open(f).size,os.path.getsize(f),flush=True)
for q in J["windows"]: page(*q)
