"""frag1teach.py face|layers|nets NET|score: fragment 1 read by the teachers (laptop; the card behind win/gpu.sh). DIR holds frag1's ct.zarr, set/frag1-ir.zarr and pieces.lst (the scored crops)
face: the labelled face as a height y(z, x) out of the label volume, slab by slab; layers: 17 layers of the scan along its normals at 9.36 um on the scan's own z, x, layer 8 at the face, layer 0 inside; nets v3|v4|st: one teacher, both layer orders, as it lies and mirrored;
score: ink above blank, by pixel (9.36 um): the whole fragment (errors by blocks of 96 pixels), the held-out and the trained pieces, each piece"""
import sys,os,json,subprocess,tempfile,time,numpy as np
B=os.environ.get("DIR",os.path.expanduser("~/ink/tch/")); L=os.environ.get("LABELS",os.path.expanduser("~/labels/")); sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))+"/.."]
V=L+"set/frag1-ir.zarr"; CT=B+"frag/frag1/ct.zarr"; NETS=dict(v3=("ink_9um@reader-v3",B+"w/v3.pth"),v4=("ink_9um@reader-v4",B+"w/v4.pth"),st=("studio@softloss-20261023",L+"dl/w/studio.safetensors"))
def face():
    from zr import read
    sh=json.load(open(V+"/.zarray"))["shape"]; H=np.full((sh[0],sh[2]),np.nan,np.float32); LAB=np.zeros((sh[0],sh[2]),np.uint8); y=np.arange(sh[1],dtype=np.float32)[None,:,None]
    for z in range(0,sh[0],64): d=min(64,sh[0]-z); x=read(V,z,0,0,d,sh[1],sh[2]); k=(x>127)|(x==1)|((x>2)&(x<14)); n=k.sum(1); H[z:z+d]=np.where(n>0,(k*y).sum(1)/np.maximum(n,1),np.nan); LAB[z:z+d]=np.where((x>127).any(1),2,n>0)
    np.savez_compressed(B+"f1.npz",H=H,LAB=LAB); print("labelled %.3f of the columns, ink %.3f of them"%((LAB>0).mean(),(LAB==2).sum()/(LAB>0).sum()))
def layers():
    from zr import read
    from scipy.ndimage import gaussian_filter as gf,binary_dilation as bd,map_coordinates as mc
    H=np.load(B+"f1.npz")["H"]; ok=np.isfinite(H); h=np.where(ok,H,0); F=np.zeros_like(H); W=np.zeros_like(H)
    for s in (2,6,20,60): w=gf(ok.astype(np.float32),s); f=gf(h,s)/np.maximum(w,1e-4); t=np.clip((w-.15)/.35,0,1)*(1-W); F+=t*f; W+=t   # the finest scale with support, coarser over holes
    F=np.where(W>.05,F/np.maximum(W,1e-3),np.nan); near=bd(ok,iterations=40)&np.isfinite(F); S=gf(np.where(np.isfinite(F),F,np.nanmedian(F)),3); gz,gx=np.gradient(S); q=np.sqrt(1+gz**2+gx**2); ny,nz,nx=-1/q,gz/q,gx/q   # outward: towards smaller y
    sh=json.load(open(CT+"/.zarray"))["shape"]; P=2560; z,x=np.meshgrid(np.arange(sh[0],dtype=np.float32),np.arange(sh[2],dtype=np.float32),indexing="ij"); O=np.lib.format.open_memmap(B+"v+0.npy","w+",np.uint8,(17,P,P))
    for a in range(0,sh[0],128):
        b=min(a+128,sh[0]); lo=max(a-24,0); C=read(CT,lo,0,0,min(b+24,sh[0])-lo,sh[1],sh[2])
        for l in range(17): t=l-8; O[l,a:b,:sh[2]]=np.where(near[a:b],np.maximum(mc(C,[z[a:b]+t*nz[a:b]-lo,S[a:b]+t*ny[a:b],x[a:b]+t*nx[a:b]],order=1,output=np.uint8),1),0)
def nets(n):
    W=os.path.expanduser("~/win"); X=W+"/nwc/out/examples/inksdk.exe"; E=dict(os.environ,NWC_MCC=W+"/mcc/mcc.exe",NWC_TUNE="0",NWC_SEARCH="0"); E["PATH"]=W+"/mcc/cuda/lib64;"+W+"/mcc/cuda/bin;"+W+"/mcc/bin;"+E["PATH"]; v=np.load(B+"v+0.npy"); q=v[8]==0; o={}
    def run(a):
        with tempfile.TemporaryDirectory(dir=B) as T:
            a.tofile(T+"/v.u8"); r=subprocess.run([X,"run",NETS[n][0],"--ckpt",NETS[n][1],"--vol",T+"/v.u8",*map(str,a.shape),"--out",T,"--dir","b"],capture_output=True,text=True,env=E)
            if r.returncode: raise SystemExit(r.stdout[-1500:]+r.stderr[-1500:])
            ok=np.fromfile(T+"/valid.u8",np.uint8).reshape(a.shape[1:])>0; return [np.where(ok,np.clip(np.rint(1+254*np.fromfile(f"{T}/{d}.f32",np.float32).reshape(a.shape[1:])),1,255),0).astype(np.uint8) for d in ("forward","reverse")]
    for m in ("","m"): f,r=run(np.ascontiguousarray(v[:,:,::-1]) if m else v); f,r=(f[:,::-1],r[:,::-1]) if m else (f,r); o["f"+m],o["r"+m]=np.where(q,0,f),np.where(q,0,r)
    np.savez_compressed(B+f"f1-{n}.npz",**o)
def score():
    LAB=np.load(B+"f1.npz")["LAB"]; sh=LAB.shape; M={}
    for k in NETS: z=np.load(B+f"f1-{k}.npz"); M[k]={o:z[o][:sh[0],:sh[1]] for o in z.files}
    U=("f","r","fm","rm"); M["mean"]={u:np.mean([M[k][u].astype(np.float32) for k in NETS],0).astype(np.uint8) for u in U}; ok=np.all([M[k]["f"]>0 for k in NETS],0)&(LAB>0); i,b=(LAB==2)&ok,(LAB==1)&ok; au=lambda x,y: (x*(np.cumsum(y)-y/2)).sum()/max(x.sum()*y.sum(),1); A=lambda m,w: au(np.bincount(m[i&w],minlength=256).astype(float),np.bincount(m[b&w],minlength=256).astype(float)); P=[]
    for l in open(B+"pieces.lst"):
        t=l.split()
        if "frag1" in l: m=np.zeros(sh,bool); z,x,d=int(t[0]),int(t[2]),int(t[3]); e=round(256*2.4/9.36); m[max(z+d//2-e,0):z+d//2+e,max(x+d//2-e,0):x+d//2+e]=1; P.append(m)
    for k in M:
        for o,w in (("all",np.ones(sh,bool)),("held out",np.any(P[:10],0)),("trained on",np.any(P[10:],0))): print("%-5s %-11s"%(k,o)," ".join("%s %.3f"%(u,A(M[k][u],w)) for u in U))
    T=((np.arange(sh[0])[:,None]//96)*100+np.arange(sh[1])[None]//96)[ok]; n,inv=np.unique(T,return_inverse=True); g=np.random.default_rng(1); y=i[ok]
    for u in ("f","r"): m=M["mean"][u][ok]; R=[(lambda w: au(np.bincount(m[y],w[y],256),np.bincount(m[~y],w[~y],256)))(np.bincount(g.integers(0,len(n),len(n)),minlength=len(n))[inv].astype(float)) for _ in range(200)]; print("mean, all,",u,"%.3f +- %.3f"%(np.mean(R),np.std(R)))
    for j,p in enumerate(P): print(j,"held" if j<10 else "seen"," ".join("%s %.3f"%(u,A(M["mean"][u],p)) for u in U))
{"face":face,"layers":layers,"score":score}[sys.argv[1]]() if sys.argv[1]!="nets" else nets(sys.argv[2])
