"""holesheet.py SURF BEFORE CT CENTRE OUT [N [SEED]]: a blind look at small holes the mover closed (docs/fibre.md, 15). N (30) closed holes by lot (each hole one ticket, 4 nodes and more), N places that were whole from the start, N/2 whole places where the surface is bent off its sheet on purpose by 6 to 9 voxels over the same shapes; shuffled, fifteen a sheet. Each place: two cuts through its middle, square to the sheet, 2 x .8 mm, one along the strip and one along the height, once bare and once with the surface that goes through it. OUT-K.jpg, the key (KEY, or OUT.key.json: who looks does not open it), OUT.answers.txt to fill in: r right sheet, w wrong, ? cannot be told.
SURF: SURF.xyz.f4, .g.u8, .state.u8 (2: laid anew), .txt; BEFORE: the strip it came from (the same rows and columns)"""
import sys,os,json,numpy as np
H0=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H0,H0+"/../..",H0+"/../../atlas"]
from scipy import ndimage as ndi
from PIL import Image,ImageDraw,ImageFont
from zr import read
S,B,CT,CEN,OUT=sys.argv[1:6]; N=int(sys.argv[6]) if len(sys.argv)>6 else 30; g=np.random.default_rng(int(sys.argv[7]) if len(sys.argv)>7 else 1); UM=float(os.environ.get("UM","9.362")); h,w=(int(v) for v in open(S+".txt").read().split()[:2]); X=np.memmap(S+".xyz.f4","f4","r",shape=(h,w,3)); m=lambda o,e: np.memmap(f"{o}.{e}.u8","u1","r",shape=(h,w)); st,gr,g0=m(S,"state"),m(S,"g"),m(B,"g"); FT=lambda s,b=1: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"%("-Bold" if b else ""),s); P=[]
for a in range(0,w,4096):   # the closed holes of the whole strip
    L,n=ndi.label((np.asarray(st[:,a:a+4096])==2)&(np.asarray(gr[:,a:a+4096])>1),np.ones((3,3)))
    for i,q in enumerate(ndi.find_objects(L)):
        k=L[q]==i+1
        if k.sum()<4 or q[0].start<70 or q[0].stop>h-70 or q[1].start+a<70 or q[1].stop+a>w-70: continue
        d=ndi.distance_transform_edt(np.pad(k,1))[1:-1,1:-1]; y,x=np.unravel_index(d.argmax(),d.shape); P.append((q[0].start+int(y),q[1].start+a+int(x),k,q[0].start,q[1].start+a))
print("closed holes of 4 nodes and more:",len(P)); T=[P[i] for i in g.permutation(len(P))[:N]]; J=[("closed",r,c,None) for r,c,*_ in T]; whole=[]
while len(whole)<N+N//2:
    r,c=int(g.integers(70,h-70)),int(g.integers(70,w-70)); q=np.s_[r-14:r+15,c-14:c+15]
    if (np.asarray(gr[q])>1).all() and (np.asarray(g0[q])>1).all() and (np.asarray(st[q])<2).all(): whole.append((r,c))
J+=[("whole",r,c,None) for r,c in whole[:N]]
for r,c in whole[N:]: k=P[int(g.integers(len(P)))][2]; k=k if min(k.shape)>4 else np.ones((7,9),bool); J.append(("bent",r,c,(k,float(g.choice([-1,1])*g.uniform(6,9)))))
J=[J[i] for i in g.permutation(len(J))]; Z=4.; W,H=int(2000/UM*Z),int(800/UM*Z); Wo=480; Ho=round(H*Wo/W); c0=np.loadtxt(CEN); c0=c0[np.argsort(c0[:,0])]
def place(r,c,bend):
    R=66; x=2*np.asarray(X[r-R:r+R+1,c-R:c+R+1]).astype("f8")-.5; ok=np.isfinite(x[...,0]); s=np.stack([ndi.gaussian_filter(np.nan_to_num(x[...,i]),3)/np.maximum(ndi.gaussian_filter(ok.astype("f8"),3),1e-3) for i in range(3)],-1); n=np.cross(np.gradient(s,axis=0),np.gradient(s,axis=1)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
    if bend: k,b=bend; u=np.zeros((2*R+1,2*R+1)); a=[R-v//2 for v in k.shape]; k=k[:2*R-2,:2*R-2]; a=[max(v,0) for v in a]; u[a[0]:a[0]+k.shape[0],a[1]:a[1]+k.shape[1]]=k; u=ndi.gaussian_filter(u,1); u/=u.max(); x=x+b*u[...,None]*n
    p=x[R,R] if ok[R,R] else s[R,R]; m_=n[R,R]; mid=np.array([p[0],np.interp(p[0],c0[:,0],c0[:,1]),np.interp(p[0],c0[:,0],c0[:,2])]); m_=m_*(np.sign(((p-mid)*m_).sum()) or 1); O=[]
    for ax in (1,0):
        t=np.gradient(s,axis=ax)[R,R]; t=t-(t@m_)*m_; t/=np.linalg.norm(t); o=np.cross(t,m_); A=(np.arange(W)-W/2)/Z; D=-(np.arange(H)-H/2)/Z; q=p+A[None,:,None]*t+D[:,None,None]*m_; lo=np.floor(q.reshape(-1,3).min(0)).astype(int)-1; hi=np.ceil(q.reshape(-1,3).max(0)).astype(int)+2; V=read(CT,*map(int,lo),*map(int,hi-lo)).astype("f4"); im=ndi.map_coordinates(V,[(q[...,k]-lo[k]).ravel() for k in range(3)],order=1).reshape(H,W); l1,l2=np.percentile(im,[1,99.6]); im=Image.fromarray((np.clip((im-l1)/max(l2-l1,1),0,1)*255).astype("u1")).convert("RGB"); jm=im.copy(); E=ImageDraw.Draw(jm); e=((x-p)*o).sum(-1); x_,e_=(x,e) if ax==1 else (x.swapaxes(0,1),e.T); last=None
        for j in range(x_.shape[1]):   # where the surface crosses the cut's plane, near its middle row
            v=e_[:,j]; z=np.nonzero(v[:-1]*v[1:]<=0)[0]; z=z[abs(z-R)<25]
            if not len(z): last=None; continue
            i=z[abs(z-R).argmin()]; f=v[i]/(v[i]-v[i+1]) if v[i]!=v[i+1] else 0; b=x_[i,j]*(1-f)+x_[i+1,j]*f-p; b=((b@t)*Z+W/2,H/2-(b@m_)*Z)
            if last: E.line([last,b],fill=(255,150,0),width=4)
            last=b
        O+=[im.resize((Wo,Ho),Image.LANCZOS),jm.resize((Wo,Ho),Image.LANCZOS)]
    return O
key=[]
for s in range(0,len(J),15):
    q=J[s:s+15]; im=Image.new("RGB",(4*(Wo+6)+70,len(q)*(Ho+8)+64),"white"); D=ImageDraw.Draw(im); D.text((70,8),"Each place: a cut along the strip (bare, then with our surface in orange) and a cut along the height (the same), 2 x 0.8 mm. The core of the scroll is below.",fill="black",font=FT(18,0)); D.text((70,32),"In the middle of each cut: does the line stay on one sheet, along its lower edge? r right, w wrong, ? cannot be told",fill="black",font=FT(18))
    for i,(kind,r,c,b) in enumerate(q):
        y=60+i*(Ho+8); D.text((8,y+Ho//2-16),str(s+i+1),fill="black",font=FT(28)); key.append(dict(n=s+i+1,kind=kind,row=r,column=c,bent=b[1] if b else 0))
        for j,v in enumerate(place(r,c,b)): im.paste(v,(70+j*(Wo+6),y)); D.line([(70+j*(Wo+6)+Wo//2,y),(70+j*(Wo+6)+Wo//2,y+10)],fill=(255,220,0),width=3)
    im.save(f"{OUT}-{s//15+1}.jpg",quality=84)
json.dump(key,open(os.environ.get("KEY",OUT+".key.json"),"w")); open(OUT+".answers.txt","w").write("".join(f"{k['n']} \n" for k in key)); print(len(key),"places on",-(-len(J)//15),"sheets")
