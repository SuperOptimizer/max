# deeptest.py: one box of PHerc0257 with the trainer's --deep 1, 2, 3 and without, against the rule in numpy
import sys,os,subprocess,re,shutil,numpy as np; sys.path.insert(0,"/root/arm"); import feed; from concurrent.futures import ThreadPoolExecutor
R=dict(l.split()[:2] for l in open("/root/arm/p7/remote.txt") if len(l.split())==2); s=[k for k in R if "/scans/20261223202814" in k][0]; d=[k for k in R if "/dense/20261223202814" in k][0]
D="/root/chkd"; S=D+"/scans/"+s.split("/")[-2]+"/0"; L=D+"/dense/"+d.split("/")[-2]+"/0"; c=np.load("/root/arm/p7/counts/"+d.split("/")[-2][:-5]+".npz"); m=c["n"].reshape(len(c["n"]),3,-1).sum(2); k=c["k"]; g=np.flatnonzero((k[:,0]>50)&(m[:,0]>5e5)); i=g[np.argsort(-m[g,1])[40]]; q=k[i]-1; print("chunk",k[i],"ink over half",m[i,1])
C=[tuple(int(v) for v in q+np.array(e)-1) for e in np.ndindex(5,5,5)]; EX=ThreadPoolExecutor(32)
for l,u in ((S,R[s]),(L,R[d])):
    a=feed.Arr(l,u)
    def one(p):
        try: a.fetch([p])
        except feed.Missing: pass
    list(EX.map(one,C))
o=q*128; I="1 0 0 0 0 1 0 0 0 0 1 0"; open(D+"/w.lst","w").write("%d %d %d 384 %s - 9.362 %s %s\n"%(*o,S,L,I)*4)
f=D+"/b.raw"; subprocess.run(["/root/maxx/out/box",L,*[str(int(v)) for v in o],"384","384","384",f],check=True,capture_output=True); w=np.fromfile(f,"u1").reshape(384,384,384); v=w[40:344,40:344,40:344]; dep=(v.astype(int)-3)&3; ink=v>2; p=(v.astype(float)-1)/254
print("codes by depth 0..3:",[int((ink&(dep==j)).sum()) for j in range(4)],"share of papyrus known %.3f"%((v==1)|ink).mean())
for n in (0,1,2,3):
    keep=ink&((dep<n) if n else True); unk=ink&~keep&(p>.276); kn=((v==1)|ink)&~unk; x=np.where(keep,np.clip((p-.276)/.484,0,1),0); print("numpy deep",n,"known papyrus %d, ink %d"%(kn.sum(),x[kn].sum()))
    r=subprocess.run(["/root/maxd/out/first24","train",D+"/w.lst",D+"/out","--hold","/root/ph2/run/mix.boxes","--dry","4","--solid","5279045,142384,4","--level",".276,.760","--degrade","/root/degrade9.bin","--net24","8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1","--out","2.4"]+(["--deep",str(n)] if n else []),capture_output=True,text=True,env={**os.environ,"NWC_STORE_BF16":"40"})
    print("  trainer",re.findall(r"known papyrus (\d+), the ink in it (\d+)",r.stdout+r.stderr) or (r.stdout+r.stderr)[-300:])
shutil.rmtree(D)
