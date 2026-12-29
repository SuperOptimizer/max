"""back.py: the back of the sheet on cuts across the turns"""
import numpy as np
from scipy.ndimage import uniform_filter1d as uf
def back(G,LO,way,air=52.,full=98.,c1=.12,c2=1.,p1=.12,p2=1.2,most=44,least=5):
    """G [cuts][depth][pixels] grey, depth LO.. in voxels, way [cuts][pixels] to the next turn (nan: unknown): b [cuts][pixels] voxels from the written side to the sheet's back, gap [cuts][pixels]: how clear the air behind it is, 0..1"""
    p=np.clip((uf(G.astype("f4"),3,2)-air)/(full-air),0,1); o=-LO; n=p.shape[2]; L=np.arange(least,most); q=np.concatenate([p,np.repeat(p[:,-1:],4,1)],1); inside=np.cumsum(1-p[:,o+1:],1); C=np.empty((len(L),)+way.shape,"f4"); A=np.empty_like(C)
    for i,b in enumerate(L):
        a=(q[:,o+b+1]+q[:,o+b+2]+q[:,o+b+3])/3; w=np.nan_to_num(way,nan=99); A[i]=1-a; a=np.where(b>=w-3,np.minimum(a,.35),a); C[i]=c1*inside[:,b-1]+c2*a+np.where(b>w+2,1.5,0)
    C=C.transpose(1,0,2); m,k=C.shape[:2]; S=C[:,:,0].copy(); B=np.zeros((n,m,k),"i1"); R=np.arange(m)[:,None]; K=np.arange(k)[None]
    for i in range(1,n):
        P=np.pad(S,((0,0),(2,2)),constant_values=1e9); T=np.stack([P[:,2:-2],P[:,1:-3]+p1,P[:,3:-1]+p1,P[:,:-4]+2*p1,P[:,4:]+2*p1]); t=T.argmin(0); v=np.take_along_axis(T,t[None],0)[0]; j=S.argmin(1); l=S[np.arange(m),j][:,None]+p2; jump=l<v; fr=K+np.array([0,-1,1,-2,2])[t]; B[i]=np.where(jump,j[:,None],fr); S=np.where(jump,l,v)+C[:,:,i]; S-=S.min(1,keepdims=True)
    b=np.zeros((m,n),int); j=S.argmin(1)
    for i in range(n-1,-1,-1): b[:,i]=j; j=B[i,np.arange(m),j]
    return L[b],np.take_along_axis(A.transpose(1,0,2),b[:,None],1)[:,0]
if __name__=="__main__":
    import sys; from PIL import Image, ImageDraw
    n,c0,c1,lo,hi=sys.argv[1],*map(int,sys.argv[2:6]); a,b=float(sys.argv[6]),float(sys.argv[7]); R=[int(r) for r in sys.argv[9:]]; d=(hi-lo)//2; w=np.fromfile(n+".pic.u8","u1").reshape(len(R)*(d+4)*2,-1); w=w[:,:w.shape[1]//4*4].reshape(len(w),-1,4).mean(2); G=np.stack([w[k*(d+4)*2:k*(d+4)*2+2*d] for k in range(len(R))]); sp=np.load("space.npz")["S"]; j=np.arange(G.shape[2])/2+c0; way=np.stack([np.interp(j/13-.5,np.arange(sp.shape[1]),np.nan_to_num(sp[min(r//16,172)],nan=99))*2 for r in R]); T,A=back(G,lo,way); x0,x1=int((a/.00749-c0)*2),int((b/.00749-c0)*2); W=1480; vz=int(sys.argv[8]); h=min(2*d,60)*vz; im=Image.new("RGB",(W+50,len(R)*(h+3)),"white"); D=ImageDraw.Draw(im)
    for i in range(len(R)):
        k=len(R)-1-i; g=G[k][-lo-10:-lo+50,x0:x1]; l,u=np.percentile(g,(1,99.7)); im.paste(Image.fromarray(((g-l)/(u-l)*255).clip(0,255).astype("u1")).resize((W,h),Image.LANCZOS),(50,i*(h+3))); D.text((4,i*(h+3)+h//2),str(R[k]),fill="black"); xs=50+(np.arange(x1-x0)+.5)/(x1-x0)*W
        for t,c in ((T[k][x0:x1],(255,60,40)),(np.zeros(x1-x0),(60,160,255))): D.line([(float(x),i*(h+3)+(v+10.5)*vz) for x,v in zip(xs,t)],fill=c,width=1)
    im.save("back.png"); print(im.size); c=np.arange(T.shape[1])/2*.00749+c0*.00749
    for s in np.arange(a,b,.2): k=(c>=s)&(c<s+.2); print("%.1f"%s,"thick, middle of all cuts %.0f"%np.median(T[:,k]),"where air shows behind %.0f"%np.median(T[:,k][A[:,k]>.7]) if (A[:,k]>.7).any() else "", "share %.2f"%(A[:,k]>.7).mean())
