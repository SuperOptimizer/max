"""fine.py (on a rented card; strips/fine1667): a piece of our strip of PHerc1667 at 2.4 um a voxel, read by the organisers' canonical 2 um net, to tell what of a map's quality comes from the surface and what from the resolution and the reader.
  ours: 94 layers of the raw scan along our own surface (tools/atlas/patch.py's: the one ink.py reads at 9.6 um), side facing the core, papyrus first, mirrored as a reader sees it; the middle 62 to the net. fine/PIECE.png: 4.8 um a pixel, as the strip is stored (column 0 at the core side). In the pieces of SHIFT also with the layers moved: shift/PIECE_S.png (S > 0: towards the core)
  theirs: the organisers' own surface volume (109 layers) of the same ground: at 2.4 um in the squares CHECK, both layer orders (that must give their published map back), and at 9.6 um the readers V3, V4 and Studio on all of it, both orders: theirs/*.npy"""
from collections import Counter
import json,os,shutil,subprocess,sys,threading,time,urllib.request,urllib.error,queue
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import numpy as np; from scipy import ndimage as ndi
J0=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[J0+"/tools/atlas",J0+"/tools"]
import patch,strip,ct
Q=json.load(open(J0+"/fine.json")); OUT=os.environ["OUT"]; KEEP=os.environ.get("KEEP",OUT); T="/dev/shm/fine"; X=os.environ["INKSDK"]; W="/root/atlas/w/"; C=128; T0=time.time()
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/"; SCAN=B+"volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0"; SH=(37076,15229,15229); N=92; UPN=32; E=64   # the scan is read from the open data's packed copy, which is voxel for voxel the raw one, in pieces of 64^3: a sixth of the traffic
Q8="https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0"   # the mirror's copy (volcomp, quality 8): the ten pieces of SHIFT are read from it too: shift/PIECE_q8.png
say=lambda *a: print("%6.0f"%(time.time()-T0),*a,flush=True); GB=[0]
def get(u,n):
    for t in range(9):
        try: b=urllib.request.urlopen(u,timeout=60).read(); GB[0]+=len(b); assert len(b)==n,(u,len(b)); return b
        except urllib.error.HTTPError as e:
            if e.code==404: return b""
        except OSError: pass
        time.sleep(t)
    raise RuntimeError(u)
def place(i):
    """a piece's places and normals on its vertices (4 a node), in voxels of 2.4 um; the ground that counts"""
    ST=strip.Strip(J0+"/s"); g=ST(None,i); p=patch.Patch(g,9.596); v=np.arange(N*4+1)*p.px; y,x=np.meshgrid(v,v,indexing="ij"); a,n=p.at(y,x); k,_=ST.pixels(i,p.H,p.W,p.px); return ((a+.5)*4-.5).astype("f4"),n.astype("f4"),k&p.ok
def need(a,n,far=36):
    S=set(); g=[ndi.zoom(np.stack([a[...,k] for k in range(3)],-1),(2,2,1),order=1),ndi.zoom(n,(2,2,1),order=1)]
    for d in np.linspace(-far,far,7):
        q=(g[0]+g[1]*d).reshape(-1,3); S|=set(map(tuple,np.unique(np.concatenate([np.floor(q-1),np.floor(q+2)]).astype(int)//E,axis=0)))
    return {k for k in S if all(0<=k[j]*E<SH[j] for j in range(3))}
def needs(z): return need(*z)
def cut(a):
    """a tile of 64 vertices (fewer at the end): 94 layers of 512 x 512 pixels, trilinear"""
    o,i0,j0,A,M,d,E=a; yy,xx=np.meshgrid(np.arange(min(512,N*UPN-i0))/8.,np.arange(min(512,N*UPN-j0))/8.,indexing="ij"); assert yy.max()<=A.shape[0]-1 and xx.max()<=A.shape[1]-1,A.shape; f=lambda q:np.stack([ndi.map_coordinates(q[...,k],[yy,xx],order=1,output="f4") for k in range(3)],-1); P,n=f(A),f(M); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
    e=np.concatenate([(P+n*s).reshape(-1,3) for s in (-47,46)]); lo=np.maximum(np.floor(e.min(0)).astype(int)-1,0); hi=np.minimum(np.ceil(e.max(0)).astype(int)+2,SH); assert np.prod(np.maximum(hi-lo,1).astype("i8"))<2e9,("a box too large",i0,j0,lo.tolist(),hi.tolist()); V=np.zeros(np.maximum(hi-lo,1),"u1")
    for z in range(lo[0]//E,(hi[0]-1)//E+1):
        for y in range(lo[1]//E,(hi[1]-1)//E+1):
            for x in range(lo[2]//E,(hi[2]-1)//E+1):
                q=f"{d}/c/{z}/{y}/{x}"
                if not os.path.exists(q) or not os.path.getsize(q): continue   # (no piece there: the scan is empty; a piece the list left out would show in "missing")
                c=np.memmap(q,"u1","r",shape=(E,E,E)); b=np.array([z,y,x])*E; l,h=np.maximum(lo,b),np.minimum(hi,b+E); V[tuple(slice(*s) for s in zip(l-lo,h-lo))]=c[tuple(slice(*s) for s in zip(l-b,h-b))]
    R=np.memmap(o,"u1","r+",shape=(94,N*UPN,N*UPN)); H,L=yy.shape; P,n=np.moveaxis(P-lo,-1,0).astype("f4"),np.moveaxis(n,-1,0)
    for s in range(94): R[s,i0:i0+H,j0:j0+L]=np.rint(ndi.map_coordinates(V,P+n*(s-47),order=1,output="f4",mode="nearest"))
def net(prof,ck,V,*a):
    d=T+"/net%d"%threading.get_ident(); os.makedirs(d,exist_ok=True); V.tofile(d+"/v.u8"); t=time.time(); r=subprocess.run([X,"run",prof,"--ckpt",W+ck,"--vol",d+"/v.u8",*map(str,V.shape),"--out",d,*a],capture_output=True,text=True)
    if r.returncode: say((r.stdout+r.stderr)[-1500:]); raise SystemExit(1)
    ok=np.fromfile(d+"/valid.u8","u1").reshape(V.shape[1:])>0; o={k:np.where(ok,np.clip(np.rint(1+254*np.fromfile(f"{d}/{k}.f32","f4").reshape(V.shape[1:])),1,255),0).astype("u1") for k in ("forward","reverse") if os.path.exists(f"{d}/{k}.f32")}; shutil.rmtree(d); return o,time.time()-t
half=lambda m:(m.astype("f4").reshape(m.shape[0]//2,2,m.shape[1]//2,2).mean((1,3))+.5).astype("u1")
BIG=("--tile","512","--stride","384","--batch","1")
def theirs():
    o=KEEP+"/fine/theirs"; os.makedirs(o,exist_ok=True); U=B+Q["volume"]; have=lambda *n: all(os.path.exists(f"{o}/{k}.npy") for k in n)
    for f in os.listdir(J0+"/have") if os.path.isdir(J0+"/have") else []: shutil.copy(J0+"/have/"+f,o)
    def keep(n,a): np.save(f"{o}/.{n}.npy",a); os.rename(f"{o}/.{n}.npy",f"{o}/{n}.npy")
    def box(l,y0,y1,x0,x1):
        V=np.zeros((109,y1-y0,x1-x0),"u1"); assert not (y0%C or x0%C or y1%C or x1%C)
        def one(k): b=get(f"{U}/{l}/0/{k[0]}/{k[1]}",109*C*C); b and V.__setitem__(np.s_[:,k[0]*C-y0:k[0]*C-y0+C,k[1]*C-x0:k[1]*C-x0+C],np.frombuffer(b,"u1").reshape(109,C,C))
        with ThreadPoolExecutor(48) as e: list(e.map(one,[(y,x) for y in range(y0//C,y1//C) for x in range(x0//C,x1//C)]))
        return V
    for n,(y0,y1,x0,x1) in Q["check"].items():
        if have(*(f"canon-{n}-{s}" for s in ("f","r","f512"))): continue
        V=box(0,y0,y1,x0,x1); say("theirs, a square at 2.4 um",n,V.shape,"empty %.3f"%(V[54]==0).mean())
        for s,A in (("f",V[23:85]),("r",V[85:23:-1])): m,t=net("canonical_2um@r152-3ddec-v2-l5-epoch13","canon.ckpt",np.ascontiguousarray(A),"--dir","f"); keep(f"canon-{n}-{s}",half(m["forward"])); say(n,s,"%.0f s"%t)
        m,t=net("canonical_2um@r152-3ddec-v2-l5-epoch13","canon.ckpt",np.ascontiguousarray(V[23:85]),"--dir","f",*BIG); keep(f"canon-{n}-f512",half(m["forward"])); say(n,"windows of 512: %.0f s"%t)
    if have(*(f"{n}-{s}" for n in ("v3","v4","st") for s in "fr")): return
    y0,y1,x0,x1=Q["all"]; V=box(2,y0,y1,x0,x1); say("theirs at 9.6 um a pixel",V.shape); k=9.362/2.399; f=9.596/9.362; L=[]
    for s in range(-8,9):   # a layer of 9.362 um: the mean of the 2.4 um layers it covers
        a,b=54.5+(s-.5)*k,54.5+(s+.5)*k; z=np.arange(109); w=np.clip(np.minimum(z+1,b)-np.maximum(z,a),0,1)/k; m=sum(V[j].astype("f4")*w[j] for j in np.flatnonzero(w)); assert w.sum()>.99; h,w=int(m.shape[0]*f),int(m.shape[1]*f); yy,xx=np.meshgrid((np.arange(h)+.5)/f-.5,(np.arange(w)+.5)/f-.5,indexing="ij"); L.append(np.rint(ndi.map_coordinates(m,[yy,xx],order=1,output="f4",mode="nearest")).astype("u1"))
    L=np.stack(L)
    for n,p,ck in (("v3","ink_9um@reader-v3","v3.pth"),("v4","ink_9um@reader-v4","v4.pth"),("st","studio@softloss-20261023","studio.safetensors")):
        if have(n+"-f",n+"-r"): continue
        m,t=net(p,ck,L,"--dir","b"); [keep(f"{n}-{s[0]}",v) for s,v in m.items()]; say(n,L.shape,"%.0f s"%t,list(m))
def ours(first):
    from PIL import Image; F=KEEP+"/fine"; [os.makedirs(F+k,exist_ok=True) for k in ("","/shift")]; q=queue.Queue(2); L=[i for i in Q["pieces"] if not os.path.exists(f"{F}/{i}.png")]; bad=[]; tm=dict(fetch=0.,cut=0.,net=0.); b8=[0]
    def feed():
        try:
            with ProcessPoolExecutor(int(float(os.environ.get("CORES","12")))-1) as e:
                d="/root/ct"; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); G=list(e.map(place,L)); D=list(e.map(needs,[(a,n,47 if i in Q["shift"] else 36) for i,(a,n,_) in zip(L,G)])); left=Counter(k for K in D for k in K); say("pieces of the scan",len(left),"= %.0f GB"%(len(left)*E**3/1e9))   # (a piece of the scan goes when the last piece of the strip that needs it is cut)
                for i,(a,n,ok),K in zip(L,G,D):
                    t=time.time()
                    p=d+"/packed"; H=[k for k in K if not os.path.exists(f"{d}/c/%d/%d/%d"%k)]
                    if H: ct.get(ct.url(SCAN),p,H,64); list(e.map(ct.plain,ct.blocks(p,d,H))); shutil.rmtree(p)
                    u=time.time(); o=f"{T}/v{i}"; np.memmap(o,"u1","w+",shape=(94,N*UPN,N*UPN)); tiles=lambda o,d,E:list(e.map(cut,[(o,r,c,a[r//8:r//8+65,c//8:c//8+65],n[r//8:r//8+65,c//8:c//8+65],d,E) for r in range(0,N*UPN,512) for c in range(0,N*UPN,512)])); tiles(o,d,E)
                    if i in Q["shift"]: d8="/root/ct8"; shutil.rmtree(d8,ignore_errors=True); os.makedirs(d8); K8=sorted({tuple(v//2 for v in k) for k in K}); g8=ct.GOT[1]; ct.get(Q8,d8+"/packed",K8,32); list(e.map(ct.plain,ct.blocks(d8+"/packed",d8,K8))); b8[0]+=ct.GOT[1]-g8; o8=o+"q"; np.memmap(o8,"u1","w+",shape=(94,N*UPN,N*UPN)); tiles(o8,d8,128); shutil.rmtree(d8)
                    for k in K:
                        left[k]-=1
                        if not left[k] and os.path.exists(f"{d}/c/%d/%d/%d"%k): os.remove(f"{d}/c/%d/%d/%d"%k)
                    tm["fetch"]+=u-t; tm["cut"]+=time.time()-u; q.put((i,ok,len(K)))
        except BaseException as e: bad.append(repr(e)); raise
        finally: q.put(None)
    h=threading.Thread(target=feed,daemon=True); h.start(); first(); a0,a1=6*UPN,86*UPN; k=0
    while (g:=q.get()):
        i,ok,nk=g; o=f"{T}/v{i}"; V=np.memmap(o,"u1","r",shape=(94,N*UPN,N*UPN)); A=V[::-1,:,::-1]   # the side facing the core (-n), papyrus first, mirrored
        for s in ([0]+(Q["shifts"] if i in Q["shift"] else [])):
            m,t=net("canonical_2um@r152-3ddec-v2-l5-epoch13","canon.ckpt",np.ascontiguousarray(A[16+s:78+s]),"--dir","f",*BIG); tm["net"]+=t; m=half(m["forward"][:,::-1][a0:a1,a0:a1]); Image.fromarray(m).save(f"{F}/shift/{i}_{s}.png" if s else f"{F}/{i}.p.png"); s or os.rename(f"{F}/{i}.p.png",f"{F}/{i}.png")
        if i in Q["shift"]:
            V8=np.memmap(o+"q","u1","r",shape=(94,N*UPN,N*UPN)); m,t=net("canonical_2um@r152-3ddec-v2-l5-epoch13","canon.ckpt",np.ascontiguousarray(V8[::-1,:,::-1][16:78]),"--dir","f",*BIG); Image.fromarray(half(m["forward"][:,::-1][a0:a1,a0:a1])).save(f"{F}/shift/{i}_q8.png"); say(i,"quality 8: %.3f GB so far, mean difference of the voxels %.2f"%(b8[0]/1e9,np.abs(V8[::7,::5,::5].astype("i2")-V[::7,::5,::5]).mean())); del V8; os.remove(o+"q")
        if k==0: np.save(OUT+"/layers-first.npy",np.array(A[::6,1000:1600,1000:1600]))
        os.remove(o); k+=1; say(i,k,"of",len(L),nk,"pieces of the scan, %.1f GB so far"%((GB[0]+ct.GOT[1])/1e9),{a:round(b) for a,b in tm.items()})
    assert not bad,bad; shutil.copytree(F,OUT+"/fine",dirs_exist_ok=True); shutil.move(OUT+"/fine/theirs",OUT+"/theirs")
if __name__=="__main__":
    shutil.rmtree(T,ignore_errors=True); os.makedirs(T); os.makedirs(OUT,exist_ok=True); ours(theirs); json.dump(dict(seconds=time.time()-T0,gb=(GB[0]+ct.GOT[1])/1e9,scan_gb=ct.GOT[1]/1e9),open(OUT+"/done.json","w")); say("DONE")
