"""clos.py ID OUT: on a rented machine beside strips/ID/maps and new/ID/{d/strip.json,s.g.u8,s.hold.u8}: close-ups of a strip at 18.724 um a pixel (K=1: 9.362, the size the nets answer at; the names then say full-), whole height, with a cm ruler (WIN: CM0 CM1 ..), beside each a small one that says how many of the three nets go over .5 there; the smears' figures; the best squares of 2 cm for hand labels"""
import sys,os,json,glob,numpy as np,pyarrow.parquet as pq; from scipy import ndimage as ndi; from PIL import Image,ImageDraw,ImageFont; from concurrent.futures import ProcessPoolExecutor
I,O=sys.argv[1:3]; WIN=[tuple(map(float,a.split(":"))) for a in sys.argv[3].split(",")]; SM=tuple(map(float,sys.argv[4].split(":"))) if len(sys.argv)>4 else None; J=json.load(open(f"new/{I}/d/strip.json")); um=J["um"]; H,W=J["h"],J["w"]; f=8*um/9.362; HP,WP=int(H*f),int(W*f); NET=("v3","v4","st"); cm=lambda c:int(round(c*1e4/9.362)); os.makedirs(O,exist_ok=True); F=lambda n:ImageFont.load_default(n); Z=int(os.environ.get("K","2")); assert Z in (1,2); NAME="near" if Z==2 else "full"; ALONE=os.environ.get("ALONE","")   # ALONE=300:318,..: there also each net by itself, at 18.724 um
P=sorted(glob.glob(f"strips/{I}/maps/*.parquet"))
def part(a):   # one map file: what of it falls into the windows (2 x 2 pixels as one), and all of it at 6 x 6
    p,K=a; t=pq.read_table(p,columns=["top","left","width","height"]+[n+"_core" for n in NET]); d=t.to_pydict() if False else None; T,L,w_,h_=(t.column(k).to_numpy() for k in ("top","left","width","height")); o=[]; c=[]
    for i in range(len(T)):
        a=[np.frombuffer(t.column(n+"_core")[i].as_buffer(),"u1").reshape(h_[i],w_[i]) for n in NET]; V=np.stack(a)
        def cut(V,y,x,k):   # onto the raster of k x k pixels, whole cells only
            ya,xa=-(-y//k)*k,-(-x//k)*k; yb,xb=(y+V.shape[1])//k*k,(x+V.shape[2])//k*k; q=V[:,ya-y:yb-y,xa-x:xb-x]; s=q.reshape(3,(yb-ya)//k,k,(xb-xa)//k,k); e=(s>0).all((0,2,4)); return ya//k,xa//k,np.where(e,s.astype("u4").sum((2,4))/(k*k),0).round().astype("u1")
        for j,(x0,x1) in enumerate(K):
            if L[i]<x1 and L[i]+w_[i]>x0: o.append((j,*cut(V,int(T[i]),int(L[i]),Z)))
        c.append(cut(V,int(T[i]),int(L[i]),6))
    return o,c
def ruler(g,x0,k,rgb=False,B=1):   # g seen from the core: columns turned round; x0: its first column, in pixels of 9.362 um
    h,w=g.shape[:2]; I_=Image.new("RGB" if rgb else "L",(w,h+154*B),(255,)*3 if rgb else 255); I_.paste(Image.fromarray(np.ascontiguousarray(g[:,::-1])),(0,110*B)); D=ImageDraw.Draw(I_); n=1 if k<4 else 2
    for q in range(int(np.ceil(x0*9.362e-4)),int((x0+w*k)*9.362e-4)+1):
        u=w-1-(cm(q)-x0)/k; D.line((u,88*B,u,110*B),fill=0,width=5*B if k<4 else 2); D.text((u,20*B if k<4 else 60),f"{q} cm",fill=0,font=F(60*B if k<4 else 22),anchor="ma") if q%n==0 and 80<u<w-80 else None
    return I_,D
def main():
    K=[(cm(a),cm(b)) for a,b in WIN]+([(cm(SM[0]),cm(SM[1]))] if SM else []); R=[np.zeros((3,HP//Z+1,(b-a)//Z+2),"u1") for a,b in K]; A=np.zeros((3,HP//6+1,WP//6+1),"u1")
    with ProcessPoolExecutor(12) as e:
        for o,c in e.map(part,[(p,K) for p in P],chunksize=2):
            for j,y,x,q in o:
                x-=K[j][0]//Z; a,b=max(x,0),min(x+q.shape[2],R[j].shape[2]); a<b and np.maximum(R[j][:,y:y+q.shape[1],a:b],q[:,:,a-x:b-x],out=R[j][:,y:y+q.shape[1],a:b])
            for y,x,q in c: h=min(q.shape[1],A.shape[1]-y); w=min(q.shape[2],A.shape[2]-x); np.maximum(A[:,y:y+h,x:x+w],q[:,:h,:w],out=A[:,y:y+h,x:x+w])
    print("laid",A.shape,flush=True); np.save(O+"/three-56um.npy",A)
    for (a,b),k,V in zip(WIN+([SM] if SM else []),K,R):
        n=f"{a:g}-{b:g}cm"; ok=V.all(0); m=(V.astype("f4").mean(0)-1)/254; g=np.where(ok,255*(1-np.clip((m-.1)/.8,0,1)),200).astype("u1")
        I_,D=ruler(g,k[0],Z,B=2//Z); D.text((6,I_.height-80//Z),"Mean of Reader V3, Reader V4 and Studio: answers of nets, not checked. The side facing the core, seen from the core; which end was up is not known. Ruler: cm from the core.",fill=0,font=F(60//Z)); I_.save(f"{O}/{NAME}-{n}.jpg",quality=88); q=I_   # and a small one for a slow line, under 2.9 MB
        for k_,Q in ((Z/2,80),(Z/2,70),(Z*.375,80),(Z*.3,80),(Z*.25,75)):
            q=I_ if k_==1 else I_.resize((int(I_.width*k_),int(I_.height*k_)),Image.LANCZOS); q.save(f"{O}/small-{n}.jpg",quality=Q)
            if os.path.getsize(f"{O}/small-{n}.jpg")<2.9e6: break
        c_=6//Z; q=V[:,:V.shape[1]//c_*c_,:V.shape[2]//c_*c_].astype("f4"); q=q.reshape(3,q.shape[1]//c_,c_,q.shape[2]//c_,c_).mean((2,4)); e=ok[:q.shape[1]*c_,:q.shape[2]*c_].reshape(q.shape[1],c_,q.shape[2],c_).all((1,3)); s=((q-1)/254>.5)&e; z=s.sum(0); C=np.full(z.shape+(3,),255,"u1"); C[~e]=200; C[z==1]=(250,190,120); C[z==2]=(80,140,220); C[z==3]=(0,0,0)
        I_,D=ruler(C,k[0],6,True); D.text((6,I_.height-34),"Over .5:  black all three nets,  blue two,  orange one alone",fill=(0,0,0),font=F(24)); I_.save(f"{O}/agree-{n}.jpg",quality=90)
        u=[((V[i][ok].astype("f4")-1)/254>.5) for i in range(3)]; U=np.stack(u); t=U.sum(0); print(n,"read %.0f cm2; over .5: V3 %.2f %% V4 %.2f %% Studio %.2f %%; of all marked ground: three nets %.2f, two %.2f, one alone %.2f (V3 %.2f V4 %.2f Studio %.2f)"%(ok.sum()*(9.362e-4*Z)**2,*(100*x.mean() for x in u),(t==3).sum()/(t>0).sum(),(t==2).sum()/(t>0).sum(),(t==1).sum()/(t>0).sum(),*((U[i]&(t==1)).sum()/(t>0).sum() for i in range(3))),flush=True)
        if f"{a:g}:{b:g}" in ALONE.split(","):   # each net by itself, and how alike their answers are, line by line of 2 mm from the top
            c_=2//Z; q=V[:,:V.shape[1]//c_*c_,:V.shape[2]//c_*c_]; q=q.reshape(3,q.shape[1]//c_,c_,q.shape[2]//c_,c_); e=(q>0).all((0,2,4)); q=(q.astype("f4").mean((2,4))-1)/254; np.savez_compressed(f"{O}/alone-{n}.npz",p=(q*254).astype("u1"),ok=e)
            for i,t in enumerate(("Reader V3","Reader V4","Studio")):
                I_,D=ruler(np.where(e,255*(1-np.clip((q[i]-.1)/.8,0,1)),200).astype("u1"),k[0],2); D.text((6,I_.height-40),t+" alone: answers of a net, not checked. The side facing the core, seen from the core; which end was up is not known. Ruler: cm from the core.",fill=0,font=F(30)); I_.save(f"{O}/alone-{t.lower().replace(' ','-')}-{n}.jpg",quality=88); I_.resize((I_.width//2,I_.height//2),Image.LANCZOS).save(f"{O}/small-alone-{t.lower().replace(' ','-')}-{n}.jpg",quality=82)
    if not SM: return
    # three nets each alone on the smears, and the mean
    V=R[-1]; G=[]; 
    for i,t in enumerate(("Reader V3 alone","Reader V4 alone","Studio alone")):
        q=V[i][:V.shape[1]//4*4,:V.shape[2]//4*4]; q=q.reshape(q.shape[0]//4,4,q.shape[1]//4,4); e=(q>0).all((1,3)); m=(q.astype("f4").mean((1,3))-1)/254; g=np.where(e,255*(1-np.clip((m-.1)/.8,0,1)),200).astype("u1"); I_,D=ruler(g,K[-1][0],8); D.text((6,I_.height-34),t+" (answers of nets, not checked)",fill=0,font=F(26)); G.append(np.array(I_))
    Image.fromarray(np.concatenate(G)).save(f"{O}/three-nets-{SM[0]:g}-{SM[1]:g}cm.jpg",quality=90)
    # squares of 2 cm
    px=6*9.362e-4; S=int(2/px); st=int(.25/px); ok=A.all(0); m=(A.astype("f4")-1)/254; z=((m>.5)&ok).sum(0); g=np.fromfile(f"new/{I}/s.g.u8","u1").reshape(H,W); hold=np.fromfile(f"new/{I}/s.hold.u8","u1").reshape(H,W); yy=(np.arange(A.shape[1])*6/f).astype(int).clip(0,H-1); xx=(np.arange(A.shape[2])*6/f).astype(int).clip(0,W-1); good=ok&(g[yy][:,xx]>=2)&(hold[yy][:,xx]==0); good[:int(60*f/6)]=0
    I2=lambda a: np.pad(np.cumsum(np.cumsum(a.astype("f8"),0),1),((1,0),(1,0))); box=lambda a: (lambda c: c[S::st][:, S::st][:(A.shape[1]-S)//st+1,:(A.shape[2]-S)//st+1]-c[:-S:st][:, S::st][:(A.shape[1]-S)//st+1,:(A.shape[2]-S)//st+1]-c[S::st][:, :-S:st][:(A.shape[1]-S)//st+1,:(A.shape[2]-S)//st+1]+c[:-S:st][:, :-S:st][:(A.shape[1]-S)//st+1,:(A.shape[2]-S)//st+1])(I2(a))
    n=box(good); a3,a2,a1=box((z==3)&good),box((z>=2)&good),box((z>=1)&good); cov=n/S/S; share=a3/np.maximum(n,1); agr=a3/np.maximum(a1,1); mm=np.where(ok,m.mean(0),0); L=[]
    for y,x in zip(*np.where((cov>.97)&(share>.02)&(share<.12))):
        q=mm[y*st:y*st+S,x*st:x*st+S]; r=ndi.gaussian_filter1d(q.mean(1),3); r=r-ndi.gaussian_filter1d(r,60); c=np.correlate(r,r,"full")[S-1:]/max((r*r).sum(),1e-9); lo,hi=int(.35/px),int(.8/px); j=int(c[lo:hi].argmax())+lo; L.append((float(c[j])*float(agr[y,x]),float(c[j]),j*px*10,float(agr[y,x]),float(share[y,x]),float(cov[y,x]),y*st*px,x*st*px))
    L.sort(reverse=True); T=[]
    for l in L:
        if all(abs(l[6]-t[6])>=2 or abs(l[7]-t[7])>=2 for t in T): T.append(l)
        if len(T)==16: break
    print("squares: score, even rows, their distance mm, agreement of three nets, share marked, trusted ground, from the strip's top cm, cm from the core"); [print("  %.3f %.2f %.1f %.2f %.3f %.3f  top %.2f..%.2f  core %.2f..%.2f"%(*t[:6],t[6],t[6]+2,t[7],t[7]+2)) for t in T]
    for n_,t in enumerate(T[:8]):
        y,x=int(t[6]/px),int(t[7]/px); q=mm[y:y+S,x:x+S]; Image.fromarray(np.kron(np.ascontiguousarray((255*(1-np.clip((q-.1)/.8,0,1))).astype("u1")[:,::-1]),np.ones((2,2),"u1"))).save(f"{O}/square-{n_+1}.png")
if __name__=="__main__": main()
