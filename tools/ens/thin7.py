# thin7.py SCAN14 URLFOLDER [N 24]: a dense volume with thin ink joins as an arm's label: address, counts, and N chunks by lot against the old volume, voxel by voxel: each must be equal, or old ink over .276 (or its edge) that is now 0
import sys,os,subprocess,shutil,numpy as np
sys.path.insert(0,"/root/arm"); import feed; from concurrent.futures import ThreadPoolExecutor
s,U=sys.argv[1:3]; N=int(sys.argv[3]) if len(sys.argv)>3 else 24; U=U.rstrip("/"); R="/root/arm/p7/remote.txt"; T=open(R).read(); old=[l.split() for l in T.splitlines() if "/dense/"+s in l][0]; v=old[0].split("/")[-2][:-5]; loc=f"/root/lab/dense/thin2/{v}-thin2.zarr/0"; url=f"{U}/{v}.zarr/0"
c=f"/root/arm/p7/counts/{v}-thin2.npz"; b=feed.get(U+"/counts.npz")[0]; open(c+".t","wb").write(b); os.replace(c+".t",c)
if loc+" " not in T: open(R,"a").write(("" if T.endswith("\n") else "\n")+loc+" "+url+"\n")
n,o=np.load(c),np.load(f"/root/arm/p7/counts/{v}.npz"); K=set(map(tuple,o["k"].tolist())); print("counts: thin %d chunks, old %d, in both %d; keys"%(len(n["k"]),len(o["k"]),len(K&set(map(tuple,n["k"].tolist())))),n.files,"sums papyrus, ink over half, air:",n["n"].reshape(len(n["n"]),3,-1).sum((0,2),dtype="i8"),o["n"].reshape(len(o["n"]),3,-1).sum((0,2),dtype="i8"))
A=[feed.Arr(loc,url),feed.Arr(old[0].replace("/root/lab","/root/chkt"),old[1])]; m=o["n"].reshape(len(o["n"]),3,-1).sum(2); I=np.random.default_rng(11).permutation(np.flatnonzero(m[:,1]>2000))[:N]; EX=ThreadPoolExecutor(32); H=np.zeros((256,256),"i8")
for i in I:
    q=np.array(o["k"][i]); w=[]
    for a in A:
        def one(e):
            p=q+np.array(e)-1
            if (p>=0).all() and (p*128<a.shape).all():
                try: a.fetch([tuple(int(x) for x in p)])
                except feed.Missing: pass
        list(EX.map(one,np.ndindex(3,3,3))); f="/root/chkt.raw"; r=subprocess.run(["/root/maxx/out/box",a.loc,*[str(int(x)*128) for x in q],"128","128","128",f],capture_output=True,text=True); assert not r.returncode,r.stderr; w.append(np.fromfile(f,"u1"))
    H+=np.bincount(w[1].astype("i8")*256+w[0],minlength=65536).reshape(256,256)
h=H; same=np.trace(h); z=h[3:,0].sum(); bad=h.sum()-same-z; lo=int(1+254*.276); print("THIN7 %s %d chunks: equal %d, old ink now unknown %d (of these under the readers' .276: %d), anything else %d; old ink %d (over half %d), left %d (over half %d); blank papyrus %d as before %d"%(s,len(I),same,z,h[3:lo,0].sum(),bad,h[3:].sum(),h[128:].sum(),h[3:,3:].sum(),h[128:,128:].sum(),h[1,1],h[1].sum()))
shutil.rmtree("/root/chkt",ignore_errors=True)
