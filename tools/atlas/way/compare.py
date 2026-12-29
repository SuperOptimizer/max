"""compare.py ID: our mean of V3, V4 and Studio against the team's published ink maps on its own segments (published.py), at the same nodes of our strip, both less their mean over 6 mm: a line a segment; the correlation, and the highest and median of 60 far places (our map moved 5 to 15 mm). team/both-NN.jpg: theirs above, ours below, as a reader sees the core side, 77 um a pixel, 16 cm a line"""
import sys,os,json,glob,numpy as np; sys.path[:0]=["strips"]; from cols import one,H,W,f,CM,N; from scipy import ndimage as ndi
D=f"strips/{N}/"; T=D+"team/"; mm=CM*10
def nodes():
    from concurrent.futures import ProcessPoolExecutor
    S=np.zeros((H+2,W+2),"f4"); C=np.zeros((H+2,W+2),"f4")
    with ProcessPoolExecutor(6) as e:
        for o in e.map(one,sorted(glob.glob(D+"maps/*.parquet"))):
            for a,b,q,n in o: S[a:a+q.shape[0],b:b+q.shape[1]]+=q[:H+2-a,:W+2-b]; C[a:a+q.shape[0],b:b+q.shape[1]]+=n[:H+2-a,:W+2-b]
    k=C[:H,:W]>=.3*f*f; return np.where(k,S[:H,:W]/np.maximum(C[:H,:W],1),np.nan)
def hp(p,g): k=np.isfinite(p); m=ndi.gaussian_filter(np.where(k,p,0),g)/np.maximum(ndi.gaussian_filter(k.astype("f4"),g),1e-3); return np.where(k,p-m,np.nan)
if __name__=="__main__":
    from PIL import Image,ImageDraw,ImageFont
    A=nodes(); P=np.load(T+"theirs.npy"); Q=np.load(T+"seg.npy"); B=np.where(P>0,P/255.,np.nan); a,b=hp(A,6/mm/2.355),hp(B,6/mm/2.355); rng=np.random.default_rng(1667); L=[l.split("\t") for l in open(T+"list.tsv").read().splitlines()[1:]]; F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",18); o=open(T+"compare.tsv","w",newline="\n"); o.write("n\tsegment\tfrom_cm\tto_cm\tcm2_both\tr\tfar_median\tfar_highest\tshift_mm\n")
    for l in L:
        n=int(l[0]); r,c=np.nonzero((Q==n)&np.isfinite(a)); 
        if len(r)<2000: print(n,l[1],"too little on both"); continue
        z=b[r,c]
        def cor(dy,dx):
            y,x=r+dy,c+dx; k=(y>=0)&(y<H)&(x>=0)&(x<W); v=np.where(k,a[np.clip(y,0,H-1),np.clip(x,0,W-1)],np.nan); k=np.isfinite(v)&np.isfinite(z); return float(np.corrcoef(z[k],v[k])[0,1]) if k.sum()>1000 else np.nan
        best=max((cor(dy,dx),dy,dx) for dy in range(-4,5,2) for dx in range(-4,5,2)); far=[]
        while len(far)<60:
            dy,dx=rng.integers(-200,201,2)
            if 65<=np.hypot(dy,dx)<=196: far.append(cor(dy,dx))
        s=[n,l[1],l[2],l[3],"%.1f"%(len(r)*CM*CM),"%.3f"%best[0],"%.3f"%np.nanmedian(far),"%.3f"%np.nanmax(far),"%.2f"%(np.hypot(*best[1:])*mm)]; print(*s,flush=True); o.write("\t".join(map(str,s))+"\n")
    o.close(); q=round(16/CM); G=lambda v:np.where(np.isfinite(v),255*(1-np.clip((v-.1)/.8,0,1)),200).astype("u1")[:,::-1]
    for i,x0 in enumerate(range(0,W,q)):
        x1=min(W,x0+q); u,v=B[:,x0:x1],A[:,x0:x1]
        if np.isfinite(u).sum()<20000 or np.isfinite(v).sum()<20000: continue
        r=np.flatnonzero((np.isfinite(u)|np.isfinite(v)).any(1)); y0,y1=r[0],r[-1]+1; I=Image.new("L",(q,2*(y1-y0)+60),255); d=ImageDraw.Draw(I); d.text((4,4),f"the team's published map, {x0*CM:.0f} to {x1*CM:.0f} cm from the core",0,font=F); I.paste(Image.fromarray(np.ascontiguousarray(G(u[y0:y1]))),(0,30)); d.text((4,y1-y0+34),"ours: mean of Reader V3, V4 and Studio on our strip",0,font=F); I.paste(Image.fromarray(np.ascontiguousarray(G(v[y0:y1]))),(0,y1-y0+60)); I.save(f"{T}both-{i:02d}.jpg",quality=90)
