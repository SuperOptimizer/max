# shellpic.py LIST OUT.png LINE..: the middle slice (the axis along which the sheets stand best) of a window: the scan, and the target laid over it (red: ink by its target, blue: blank face, green: blank by place)
import sys,os,subprocess,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"/root/sh"); sys.argv,A=["x","","","",""]+["x"],sys.argv
src=open("/root/sh/list.py").read(); ns={}; exec(src[src.index("import sys"):src.index("W,SH,L,O=")],ns); exec(src[src.index("def box"):src.index("def one")],ns); box=ns["box"]
L=open(A[1]).read().split("\n"); N=[int(v) for v in A[3:]]; F,ax=plt.subplots(2,len(N),figsize=(4.2*len(N),8.6)); os.environ.update(BOX_HOLES="1",NT_VC_DEBLOCK="0")
for j,n in enumerate(N):
    t=L[n].split(); o=np.array(t[:3],int); d=int(t[3]); um=float(t[6]); fine=um<4; q=4 if fine else 1; z=t[4][:-1]+"2" if fine else t[4]; m=(o+d//2)//q; h=int(1024*2.4/um/q); a=np.maximum(m-h//2,0)
    subprocess.run(["/root/max/out/box",z,*map(str,a),str(h),str(h),str(h),"/tmp/s.raw"],check=True); c=np.fromfile("/tmp/s.raw",np.uint8).reshape((h,)*3); v=box(t[7],a,h); k=(v>0)&(v!=2); s=int(np.argmax(k.sum((1,2)))); g=c[s].astype(float); lo,hi=np.percentile(g[g>0],(1,99.5)) if (g>0).any() else (0,1); g=np.clip((g-lo)/(hi-lo),0,1); r=np.stack([g]*3,-1); p=(v[s].astype(float)-1)/254; K=k[s]; B=v[s]==2
    r[K]=.35*r[K]+.65*np.stack([p[K],.15+0*p[K],1-p[K]],-1); r[B]=.8*r[B]+.2*np.array([0,1,0])
    for i,x in enumerate((np.stack([g]*3,-1),r)): ax[i,j].imshow(x,interpolation="nearest"); ax[i,j].axis("off")
    ax[0,j].set_title(os.path.basename(t[7])[4:-5]+"\n%.2f um, z %d"%(um,a[0]+s),fontsize=9)
plt.tight_layout(); plt.savefig(A[2],dpi=80)
