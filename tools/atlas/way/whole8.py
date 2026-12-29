"""whole8.py NUM OUT [SIDE] [ROWS] [K]: a whole strip on one sheet: the mean of V3, V4 and Studio, soft grey, ROWS (8) lines under each other, outer end first at the top left as a reader unrolls it (core side mirrored; the outer side as seen from outside: core end first), K (18) times 9.362 um a pixel, centimetres from the core on it. In the environment, NETS (cn, say) and MAPS (a folder) for other maps of the strip"""
import sys; sys.path[:0]=["strips"]; from win import *; from PIL import Image,ImageDraw,ImageFont; from concurrent.futures import ProcessPoolExecutor
sys.path.append(os.path.expanduser("~/max-wt/atlas/tools/atlas")); from strippic import lies
K=int(sys.argv[5]) if len(sys.argv)>5 else 18
def red(a):
    p,side,K,h,w=a; S=np.zeros((h,w),"f4"); C=np.zeros((h,w),"u4"); k=[f"{n}_{side}" for n in os.environ.get("NETS","v3,v4,st").split(",")]
    if not set(k)<=set(pq.read_schema(p).names): return None
    for b in pq.ParquetFile(p).iter_batches(4,columns=["top","left","height","width"]+k):
        d=b.to_pydict()
        for i in range(len(d["top"])):
            t,l,H,W=(d[x][i] for x in ("top","left","height","width")); v=sum(np.frombuffer(d[x][i],"u1").reshape(H,W).astype("f4") for x in k)/len(k); m=v>0; v=np.where(m,(v-1)/254,0)
            y=np.r_[0,np.arange(K-t%K,H,K)]; x=np.r_[0,np.arange(K-l%K,W,K)]; f=lambda q:np.add.reduceat(np.add.reduceat(q,y,0),x,1); s=f(v); c=f(m.astype("u4")); S[t//K:t//K+len(y),l//K:l//K+len(x)]+=s; C[t//K:t//K+len(y),l//K:l//K+len(x)]+=c.astype("u4")
    r,q=np.flatnonzero(C.any(1)),np.flatnonzero(C.any(0))
    return (r[0],q[0],S[r[0]:r[-1]+1,q[0]:q[-1]+1],C[r[0]:r[-1]+1,q[0]:q[-1]+1]) if len(r) else None
if __name__=="__main__":
    N,O=sys.argv[1:3]; side=sys.argv[3] if len(sys.argv)>3 else "core"; R=int(sys.argv[4]) if len(sys.argv)>4 else 8
    J=json.load(open(f"new/{N}/d/strip.json")); f=8*J["um"]/9.362; h,w=int(J["h"]*f)//K+2,int(J["w"]*f)//K+2; S=np.zeros((h,w),"f4"); C=np.zeros((h,w),"u4")
    with ProcessPoolExecutor(6) as e:
        for r in e.map(red,[(p,side,K,h,w) for p in sorted(glob.glob(os.environ.get("MAPS",f"strips/{N}/maps")+"/*.parquet"))]):
            if r: y,x,s,c=r; S[y:y+s.shape[0],x:x+s.shape[1]]+=s; C[y:y+s.shape[0],x:x+s.shape[1]]+=c
    np.savez_compressed(O+".npz",S=S,C=C); V=S/np.maximum(C,1); g=np.where(C>K*K/4,255*(1-np.clip((V-.1)/.8,0,1)),200).astype("u1"); n=int(np.ceil(w/R)); pc=1/(K*9.362e-4); T=46; F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",26); B=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",26)
    I=Image.new("L",(n+20,R*(h+T)+10+40*("z_down" in J)),255); D=ImageDraw.Draw(I); "z_down" in J and D.text((10,R*(h+T)+8),lies(J,side),0,font=F)
    if side=="core": g=g[:,::-1]
    for r in range(R):
        q=g[:,r*n:(r+1)*n]; Y=r*(h+T)+T; I.paste(Image.fromarray(np.ascontiguousarray(q)),(10,Y))
        for k in range(0,int(w/pc)+1,1):
            x=(w-1-k*pc if side=="core" else k*pc)-r*n
            if 0<=x<q.shape[1]:
                D.line((10+x,Y-(10 if k%5==0 else 5),10+x,Y-1),0,2)
                if k%5==0 and 14<x<n-30: D.text((10+x,Y-40),f"{k} cm" if k%25==0 else str(k),0,font=B if k%25==0 else F,anchor="ma")
    I.save(O,quality=88); print(I.size,"%.1f cm a line"%(n/pc))
