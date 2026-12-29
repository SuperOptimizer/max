"""writing.py ID URL OUT [look]: is there writing on a strip? From its public ink maps (URL/NAME for each NAME in ID.names, ID.json: h, w, um), which are read once and not kept; made to run on a rented machine, numpy, scipy, pyarrow, pillow.
The measure: letter-like marks in the three nets' mean at 56 um a pixel, and chains of three and more of them side by side, by the fixed rule of rowlen.py (29 December 2026). Along the strip chains are rows of writing or chance; across it (the strip turned by 90 degrees) only chance and fibres make them. z = (along - across) / sqrt(along + across): 3 and more only on strips with writing; below that it says nothing, look at the sheet (docs/ink-gen.md, "Is there writing on a strip?").
OUT.npz: the marks (left, right, top, bottom in mm, number of their box, their stretch of 40 cm), along and across, the names of the boxes, read ground (bits) and the box of each 8 x 8 pixels, so that any share of the boxes can be asked later (tenth()). look: OUT.jpg (OUT-2.jpg ..), for the eye: of every metre of the strip the place with the longest chain, then the longest left, 40 x 25 mm each, twelve on a sheet.
writing.py tenth OUT.npz ..: how often a tenth of the boxes, spread evenly (spread()), would have said "nothing" """
import sys,os,io,re,time,json,numpy as np; P=6*9.362e-3   # mm a pixel
def one(a):   # a map file as means over 6 x 6 pixels
    import urllib.request as U, pyarrow.parquet as pq
    B,n=a; N=("v3","v4","st"); o=[]
    for t in range(8):
        try: s=io.BytesIO(U.urlopen(U.Request(f"{B}/{n}",headers={"User-Agent":"python"}),timeout=90).read()); t=pq.read_table(s,columns=["top","left","width","height"]+[k+"_core" for k in N]); break
        except OSError as e: x=e; time.sleep(2+3*t)
    else: raise x
    T,L,W,H=(t.column(k).to_numpy() for k in ("top","left","width","height"))
    for i in range(len(T)):
        V=np.stack([np.frombuffer(t.column(k+"_core")[i].as_buffer(),"u1").reshape(H[i],W[i]) for k in N]); y,x=int(T[i]),int(L[i]); a,b=-(-y//6)*6,-(-x//6)*6; c,d=(y+H[i])//6*6,(x+W[i])//6*6
        if c<=a or d<=b: continue
        q=V[:,a-y:c-y,b-x:d-x].reshape(3,(c-a)//6,6,(d-b)//6,6); e=(q>0).all((0,2,4)); o.append((a//6,b//6,np.where(e,q.mean((2,4)),0).astype("f4").round().astype("u1")))
    return n,o
def letters(M,ok):   # rowlen.py's rule: strokes over .3 and .13 over their surroundings; 1 to 5 mm high, up to 6 mm wide, .25 mm2 and more, not where strokes fill over .45 of 5 x 5 mm
    from scipy import ndimage as ndi
    k=ndi.gaussian_filter(ok.astype("f4"),14)+1e-3; S=ok&(M>.3)&((ndi.gaussian_filter(M,1)-ndi.gaussian_filter(M,14)/k)>.13); d=int(5/P); f=ndi.uniform_filter(S.astype("f4"),d)/np.maximum(ndi.uniform_filter(ok.astype("f4"),d),.05); L,n=ndi.label(S,np.ones((3,3))); a=np.bincount(L.ravel(),minlength=n+1); C=[]
    for i,b in enumerate(ndi.find_objects(L)):
        h,w=[(s.stop-s.start)*P for s in b]; y,x=(b[0].start+b[0].stop)//2,(b[1].start+b[1].stop)//2
        if 1<=h<=5 and w<=6 and a[i+1]*P*P>=.25 and f[y,x]<=.45: C.append((b[1].start*P,b[1].stop*P,b[0].start*P,b[0].stop*P,y,x))
    return np.array(C,"f4").reshape(-1,6)
def part(a):   # a stretch of 40 cm, as the reader sees it (mirrored), and turned
    x,V,X=a; ok=V.min(0)>0; M=np.where(ok,(V.astype("f4").mean(0)-1)/254,0); w=V.shape[2]; r=letters(M[:,::-1],ok[:,::-1]); c=letters(M.T,ok.T); f=lambda C,g:np.c_[C[:,:4],np.array([g(*map(int,l[4:])) for l in C],"f4").reshape(-1),np.full(len(C),x)]
    return x,f(r,lambda y,q:X[y//8,(w-1-q)//8]),f(c,lambda y,q:X[q//8,y//8]),np.packbits(ok,1),ok.sum()*P*P/100
def chains(C):   # a mark's neighbour: the nearest one that begins within 2.2 mm and shares half the height of the lower of the two. Every chain of three and more: how many marks, length in mm, its middle (mm in its stretch) and its stretch
    o=[]
    for s in np.unique(C[:,5]):
        c=C[C[:,5]==s]; c=c[np.lexsort((c[:,3],c[:,2],c[:,1],c[:,0]))]; N=len(c); nx=np.full(N,-1); pv=nx.copy(); A,B,U,V=(c[:,k].tolist() for k in range(4))
        for i in range(N):
            best=9
            for j in range(i+1,N):
                if A[j]>B[i]+2.2: break
                g=A[j]-B[i]
                if g>-.5 and pv[j]<0 and abs(g)<best and min(V[i],V[j])-max(U[i],U[j])>=.5*min(V[i]-U[i],V[j]-U[j]): best=abs(g); nx[i]=j
            if nx[i]>=0: pv[nx[i]]=i
        for i in np.flatnonzero(pv<0):
            q=[i]
            while nx[q[-1]]>=0: q.append(nx[q[-1]])
            if len(q)>=3: o.append((len(q),B[q[-1]]-A[i],(A[i]+B[q[-1]])/2,np.mean([(U[k]+V[k])/2 for k in q]),s))
    return np.array(o).reshape(-1,5)
z=lambda a,c:(a-c)/max(a+c,1)**.5
def spread(A,X,share,G=None):   # boxes spread evenly: of those with half the middle box's ground and more, each next one the farthest from all chosen, more ground counting a little; until they hold SHARE of it. A: cm2 a box; X: corners in boxes; G: another beginning each time, else the box with the most ground
    U=np.flatnonzero(A>.5*np.median(A[A>0])); L=[int(G.integers(len(U))) if G else int(A[U].argmax())]; d=np.linalg.norm(X[U]-X[U[L[0]]],axis=1); q=A[U[L[0]]]
    while q<.93*share*A.sum() and len(L)<len(U):
        w=d*A[U]**.25*(G.uniform(.9,1.1,len(U)) if G else 1); w[L]=-1; j=int(w.argmax()); L.append(j); q+=A[U[j]]; d=np.minimum(d,np.linalg.norm(X[U]-X[U[j]],axis=1))
    return U[L]
corner=lambda n:[int(v)/1536 for v in re.search(r"z(\d+)-y(\d+)-x(\d+)",n).groups()]
def tenth(f):
    q=np.load(f); a,c=q["along"],q["across"]; n=[str(v) for v in q["boxes"]]; ok=np.unpackbits(q["ok"],axis=1); h,w=ok.shape[0]//8,ok.shape[1]//8; A=np.bincount(q["box"][:h,:w].ravel(),ok[:h*8,:w*8].reshape(h,8,w,8).sum((1,3)).ravel(),len(n)+1)[1:]*P*P/100; X=np.array([corner(v) for v in n]); r=(len(chains(a)),len(chains(c))); s=f"{os.path.basename(f)[:-4]}\t{A.sum():.0f} cm2\t{len(n)} boxes\t{r[0]} / {r[1]}\tz {z(*r):+.1f}"
    for g in (.1,.15):
        G=np.random.default_rng(1); Z=[]; k=[]
        for t in range(100): B=spread(A,X,g,G)+1; Z.append(z(*(len(chains(C[np.isin(C[:,4],B)])) for C in (a,c)))); k.append(len(B))
        s+=f"\t{g:.2f}: {np.mean(k):.0f} boxes, z {np.percentile(Z,10):+.1f} {np.median(Z):+.1f} {np.percentile(Z,90):+.1f}, nothing in {np.mean(np.array(Z)<=0):.2f}"
    return s
def look(A,O,f):   # places of 40 x 25 mm, none twice: the longest chain of every metre along the strip first (writing may stand in a few short stretches only), then the longest ones left; at least twelve and four more than the metres
    from PIL import Image,ImageDraw,ImageFont
    F=ImageFont.load_default(20); w,h=int(40/P),int(25/P); Q=[]; S=[]
    for n,l,x,y,s in O[np.lexsort((-O[:,1],-O[:,0]))]: W=min(STEP,A.shape[2]-int(s)); Q.append((int(s)+W-int(x/P),int(y/P),int(n)))
    far=lambda q:all(abs(q[0]-a)>w*.8 or abs(q[1]-b)>h*.8 for a,b,_ in S); m=A.shape[2]*P/1000
    for k in range(int(m)+1): S+=[q for q in Q if int(q[0]*P/1000)==k and far(q)][:1]
    for q in Q:
        if len(S)>=max(12,int(m)+5): break
        if far(q): S.append(q)
    S.sort(); T=[S[k:k+12] for k in range(0,len(S),12)]
    for t,L in enumerate(T):
        I=Image.new("L",(3*w+20,-(-len(L)//3)*(h+34)),255); D=ImageDraw.Draw(I)
        for k,(c,r,n) in enumerate(L):
            a,b=max(0,min(c-w//2,A.shape[2]-w)),max(0,min(r-h//2,A.shape[1]-h)); V=A[:,b:b+h,a:a+w][:,:,::-1]; ok=V.min(0)>0; M=(V.astype("f4").mean(0)-1)/254; X,Y=k%3*(w+10),k//3*(h+34); I.paste(Image.fromarray(np.where(ok,250-235*np.clip(M,0,1),190).astype("u1")),(X,Y+26)); D.text((X+4,Y+2),f"{(a+w/2)*P/10:.1f} cm, {(b+h/2)*P/10:.1f} cm down, {n} in a row",fill=0,font=F)
        I.save(f if t==0 else f[:-4]+f"-{t+1}.jpg",quality=88)
STEP=int(400/P)//8*8
if __name__=="__main__" and sys.argv[1]=="tenth":
    from multiprocessing import Pool
    with Pool(min(12,len(sys.argv)-2)) as p: [print(r,flush=True) for r in p.imap(tenth,sys.argv[2:])]
elif __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    I,B,O=sys.argv[1:4]; J=json.load(open(I+".json")); S=open(I+".names").read().split(); f=8*J["um"]/9.362; box=lambda n:re.sub(r"-\d+\.parquet$","",n); K={k:j+1 for j,k in enumerate(sorted({box(n) for n in S}))}; A=np.zeros((3,(int(J["h"]*f)+8)//6+1,(int(J["w"]*f)+8)//6+1),"u1"); X=np.zeros((A.shape[1]//8+1,A.shape[2]//8+1),"u2"); t0=time.time()
    with ProcessPoolExecutor(10) as e:
        for n,o in e.map(one,[(B,n) for n in S],chunksize=2):
            for y,x,q in o: h=min(q.shape[1],A.shape[1]-y); w=min(q.shape[2],A.shape[2]-x); np.maximum(A[:,y:y+h,x:x+w],q[:,:h,:w],out=A[:,y:y+h,x:x+w]); X[y//8:(y+h)//8+1,x//8:(x+w)//8+1]=K[box(n)]
        t1=time.time(); R=list(e.map(part,[(x,A[:,:,x:x+STEP],X[:,x//8:(x+STEP)//8+1]) for x in range(0,A.shape[2]//8*8,STEP)]))
    a,c=(np.concatenate([r[k] for r in R]) for k in (1,2)); p,q=chains(a),chains(c); np.savez_compressed(O+".npz",ok=np.concatenate([r[3] for r in R],1),box=X,boxes=np.array(list(K)),along=a,across=c)
    if "look" in sys.argv: look(A,p,O+".jpg")
    print("WRITING",json.dumps(dict(id=I,files=len(S),boxes=len(K),cm2=round(sum(r[4] for r in R)),marks=[len(a),len(c)],along=len(p),across=len(q),z=round(z(len(p),len(q)),2),cm=[round(float(v[:,1].sum())/10) for v in (p,q)],seconds=[round(t1-t0),round(time.time()-t1)])),flush=True)
