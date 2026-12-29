"""shift2.py ID T0:T1 B0:B1 [WIN]: as shift.py, with (1) the turn counted from the sheet's own heading (no centre needed), (2) the profile that matters: how bare a stretch of 7 mm is against the 2 cm on either side (the gap between two columns). Upper band's gaps against the lower band's, moved k turns"""
import sys,numpy as np; from scipy import ndimage as ndi; from PIL import Image,ImageDraw,ImageFont
I=sys.argv[1]; (t0,t1),(b0,b1)=[[float(v) for v in a.split(":")] for a in sys.argv[2:4]]; WN=int(sys.argv[4]) if len(sys.argv)>4 else 45; A=np.load(f"fine/{I}-56.npy",mmap_mode="r"); P=6*9.362e-4; X=np.load("m/u.xyz.npy",mmap_mode="r"); n8=8*9.366e-4; W=min(A.shape[2],int(640/P)); dx=.1; NB=int(W*P/dx); A=np.array(A[:,:int(20/P),:W])
ok=A.min(0)>0; M=np.where(ok,(A.astype("f4").mean(0)-1)/254,0); k=ndi.gaussian_filter(ok.astype("f4"),14)+1e-3; S=((ndi.gaussian_filter(M,1)-ndi.gaussian_filter(M,14)/k)*ok>.13).astype("f4")
def prof(a,b):
    r0,r1=int(a/P),int(b/P); c=(np.arange(W)*P/dx).astype(int); s=np.bincount(c,S[r0:r1].sum(0),NB+2)[:NB]; n=np.bincount(c,ok[r0:r1].sum(0),NB+2)[:NB]; g=lambda v,q:ndi.uniform_filter1d(v,q,mode="constant"); d=lambda q:g(s,q)/np.maximum(g(n,q),1e-3); inn=d(7); out=(g(s,47)*47-g(s,11)*11)/np.maximum(g(n,47)*47-g(n,11)*11,1e-3); f=(g(n,7)>.3*(r1-r0)*dx/P)&(g(n,47)>.3*(r1-r0)*dx/P); return np.where(f,(out-inn)/(out+inn+.02),np.nan)
u,l,la,lb=prof(t0,t1),prof(b0,b1),prof(b0,(b0+b1)/2),prof((b0+b1)/2,b1); cm=(np.arange(NB)+.5)*dx; H=[]
for t in np.arange(b0+1,b1-1,1.):
    p=np.array(X[int(t/n8),:int(640/n8)],"f8")*2; i=np.arange(len(p)); c=np.flatnonzero(np.isfinite(p[:,0])); q=[ndi.gaussian_filter1d(np.interp(i,c,p[c,j]),50) for j in (1,2)]; H.append(np.unwrap(np.arctan2(np.gradient(q[0]),np.gradient(q[1])))[::10])
H=np.array(H); H*=np.sign(H[:,-1]-H[:,0])[:,None]; h=np.median(H-H[:,H.shape[1]//2][:,None],0); h=np.maximum.accumulate(ndi.uniform_filter1d(h,9)); h=h+np.arange(len(h))*1e-6; hc=np.interp(cm,np.arange(len(h))*n8*10,h); print("turns in all %.1f"%((h[-1]-h[0])/2/np.pi)); turn=lambda c,k:np.interp(np.interp(c,cm,hc)+2*np.pi*k,hc,cm)
def r(x,y):
    f=np.isfinite(x)&np.isfinite(y); return np.corrcoef(x[f],y[f])[0,1] if f.sum()>150 else np.nan
K=range(-3,5); print("window, cm | a turn, cm | r at k = "+" ".join("%+5d"%k for k in K)+" | lower half against lower half")
for c0 in np.arange(14,600,15):
    s=(cm>=c0)&(cm<c0+WN); R=np.array([r(u[s],np.interp(turn(cm[s],k),cm,l)) for k in K]); 
    if np.isfinite(R).any(): m=c0+WN/2; print("%3d-%3d  %5.1f   "%(c0,c0+WN,turn(m,1)-m)+" ".join("%+.2f%s"%(v,"*" if v==np.nanmax(R) else " ") for v in R)+" | %.2f"%r(la[s],lb[s]))
np.savez("fine/prof.npz",cm=cm,u=u,l=l,h=hc)
F=ImageFont.load_default(16)
for j in range(6):   # the two bands under each other, a metre a line, .2 mm a pixel
    pass
q=4; B=np.where(ok,255*(1-np.clip((M-.1)/.7,0,1)),200)[:int(12/P)]; h_,w_=B.shape[0]//q,W//q; B=B[:h_*q,:w_*q].reshape(h_,q,w_,q).mean((1,3)); L=int(80/P/q); G=Image.new("L",(L,(h_+30)*8),255); D=ImageDraw.Draw(G)
for j in range(8):
    b=B[:,j*L:(j+1)*L][:,::-1]; y=j*(h_+30); G.paste(Image.fromarray(b.astype("u1")),(L-b.shape[1],y+24))
    for c in range(j*80,(j+1)*80,5): x=L-1-(c-j*80)/P/q; D.line((x,y+16,x,y+24),0,1); D.text((x,y),str(c),0,font=F,anchor="ma")
G.save("fine/bands.jpg",quality=85); print(G.size)
