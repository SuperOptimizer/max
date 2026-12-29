"""hide.py SITE NAME=CKPT: can a net tell ink where the scan is taken away? The site's 200 points; a block of .2, .4 or .6 mm round the point set to the crop's mean grey (as train --hide does), all else as it is: only the
surroundings can answer. Control: the surroundings, .6 mm and more away, are another place's as well, so the answer must be .5. SITE p4h: 100 ink and 100 blank points of the held-out p4h boxes on their own 9.362 um scan, chosen by a seed"""
import os,sys,json,shutil,subprocess,numpy as np
sys.path.insert(0,"../max/tools"); from zr import read
site,net=sys.argv[1:3]; nm,ck=net.split("="); N=192; H=N//2
if site=="p4h" and not os.path.exists("p4h.npz"):
    from p4h import surf
    g=np.random.default_rng(20261225); V=[];Y=[];M=[];P=[]
    for k in range(4):
        d=f"../tr/p4h/b{k}/p4h-b{k}"; p,n,y=surf(d); a=read(d+"/vol9.zarr",0,0,0,328,328,328); ok=((p>97)&(p<230)).all(1)
        for v in (True,False):
            q=g.permutation(np.nonzero(ok&(y==v))[0]); s=[]
            for i in q:
                if all(((p[i]-p[j])**2).sum()>144 for j in s): s.append(i)
                if len(s)==25: break
            for i in s: c=np.round(p[i]).astype(int); V.append(a[tuple(slice(x-H,x+H) for x in c)]); Y.append(v); M.append(n[i]); P.append(c+1000*k)
        print("box",k,len(V),flush=True)
    np.save("p4h-3d.npy",np.array(V)); np.savez("p4h.npz",y=np.array(Y),nrm=np.array(M),pos=np.array(P),um=9.362)
z=np.load(site+".npz"); y,nrm=z["y"],z["nrm"]; n=len(y); V=np.load(site+"-3d.npy",mmap_mode="r"); T=os.path.abspath(f"tmph-{site}-{nm}").replace("\\","/"); os.makedirs(T,exist_ok=True); O=f"hide-{site}-{nm}.npz"; R=dict(np.load(O)) if os.path.exists(O) else {}
g=np.random.default_rng(5); oth=[(i+int(g.integers(20,n-20)))%n for i in range(n)]; box=lambda r:tuple(slice(H-r,H+r+1) for _ in range(3))
auc=lambda s:float(((s[y][:,None]>s[~y][None])+.5*(s[y][:,None]==s[~y][None])).mean())
def mk(i,r,ctl):
    c=np.array(V[i])
    if ctl: q=box(31); f=np.array(V[oth[i]]); f[q]=c[q]; c=f
    if r: c[box(r)]=int(round(c[c>0].mean()))
    return c
open(T+"/list","w",newline="\n").write("".join(f"{i} 0 0\n" for i in range(n)))
for k,r,ctl in (("whole",0,0),("hide-.2",10,0),("hide-.4",21,0),("hide-.6",31,0),("hide-.6-other",31,1)):
    if k in R: continue
    for d in ("in","o"): shutil.rmtree(T+"/"+d,ignore_errors=True)
    os.makedirs(T+"/in"); json.dump(dict(zarr_format=2,shape=[N*n,N,N],chunks=[N]*3,dtype="|u1",compressor=None,fill_value=0,order="C",filters=None,dimension_separator="."),open(T+"/in/.zarray","w"))
    for i in range(n): mk(i,r,ctl).tofile(T+f"/in/{i}.0.0")
    q=subprocess.run(["../diag3/infer192.exe",ck,T+"/in",T+"/o","--um","9.6","--p","192","--t","192","--list",T+"/list"],capture_output=True,text=True)
    if q.returncode: sys.exit(q.stdout[-800:]+q.stderr[-800:])
    o=[]
    for i in range(n):
        a=read(T+"/o",N*i+80,80,80,32,32,32).astype("f4"); p=16+np.arange(-4,4.01,.5)[:,None]*nrm[i]; l=np.floor(p).astype(int); w=p-l; v=0
        for c in range(8): d=np.array([c>>2,c>>1&1,c&1]); v=v+np.prod(np.where(d,w,1-w),1)*a[tuple((l+d).T)]
        o.append(v.max())
    R[k]=np.array(o)/255; np.savez(O,**R)
b=[g.integers(0,n,n) for _ in range(500)]
def se(s): return np.std([((s[i][y[i]][:,None]>s[i][~y[i]][None])+.5*(s[i][y[i]][:,None]==s[i][~y[i]][None])).mean() for i in b[:200]])
print(site,nm,"; ".join("%s %.3f+-%.3f (ink over .5: %.0f%%, blank %.0f%%)"%(k,auc(R[k]),se(R[k]),100*(R[k][y]>.5).mean(),100*(R[k][~y]>.5).mean()) for k in R)); shutil.rmtree(T); print("HIDEDONE")
