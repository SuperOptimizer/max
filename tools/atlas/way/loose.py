"""loose.py NAME SRC: loose sheets laid side by side as a small strip (the form SRC.xyz.f4, .g.u8, .txt) checked, planned, cut into box files and packed: new/NAME, strips/NAME.tar, win/spot/in/NAME.txt. PHerc1447's vctomo scan, core side, maps only"""
import sys,os,json,shutil,subprocess,numpy as np
n,src=sys.argv[1:3]; H=os.path.expanduser("~").replace(chr(92),"/"); os.chdir(H+"/inkgen/atlas"); D=f"new/{n}"; os.makedirs(D+"/pub/boxes",exist_ok=True); [shutil.copy(f"{src}.{e}",f"{D}/s.{e}") for e in ("xyz.f4","g.u8","txt")]
h,w=map(int,open(D+"/s.txt").read().split()[:2]); X=np.fromfile(D+"/s.xyz.f4","<f4").reshape(h,w,3); G=np.fromfile(D+"/s.g.u8","u1").reshape(h,w); k=G>0; assert np.isfinite(X[k]).all(); v=2*X-.5; S=json.load(open("new/1447/d/strip.json"))["scan"]
print(h,w,"grades",np.unique(G,return_counts=True),"places",np.nanmin(v,(0,1)).round(),np.nanmax(v,(0,1)).round())
e=k.any(0); c=np.flatnonzero(np.diff(np.r_[0,e.astype(int),0])); R=c.reshape(-1,2); gap=R[1:,0]-R[:-1,1]; print(len(R),"runs of columns, gaps",sorted(gap)[:5],"(under 92: two sheets may meet in a piece)")
dc=np.linalg.norm(np.diff(v,axis=1),axis=2)[k[:,1:]&k[:,:-1]]; dr=np.linalg.norm(np.diff(v,axis=0),axis=2)[k[1:]&k[:-1]]; print("step along columns",np.percentile(dc,[1,50,99]).round(2),"rows",np.percentile(dr,[1,50,99]).round(2),"(8 wanted)")
C=np.array([list(map(float,l.split()[:3])) for l in open("strips/1447/centre.txt") if l.strip() and l[0]!="#"]) if os.path.exists("strips/1447/centre.txt") else None
if C is not None:
    for a,b in [r for r in R if r[1]-r[0]>8]:   # n = rows x columns as x y z must point away from the core
        q=v[:,a:b]; dR=np.gradient(q,axis=0); dC=np.gradient(q,axis=1); N=np.cross(dR[...,::-1],dC[...,::-1]); cy=np.interp(q[...,0],C[:,0],C[:,1]); cx=np.interp(q[...,0],C[:,0],C[:,2]); o=N[...,0]*(q[...,2]-cx)+N[...,1]*(q[...,1]-cy); f=np.nanmean((o>0)[np.isfinite(o)]); f<.9 and print("SHEET at columns",a,b,"points away from the core on only %.2f"%f)
r=lambda *a:print(subprocess.run([sys.executable,*map(str,a)],capture_output=True,text=True,cwd=D,check=True,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")).stdout[-600:]); M=H+"/max-wt/atlas/tools/atlas/"
r(M+"strip.py","s","d","PHerc1447",S,8.64,"--core","-n","--known","--bar",16072,"--nolabels","--jobs",6); r(M+"boxes.py","d","pub/boxes",90,f"file:///root/atlas/{n}/boxes")
