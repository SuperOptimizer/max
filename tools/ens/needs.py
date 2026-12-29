"""needs.py LIST..: the scan chunks that the lists' blocks read (32 voxels round them, as havit.py counts), by scan: how many, how many are here (SCAN.done), and about how many GB the rest is (the mean size of those that are here). Quick; havit.py stays the check before a start"""
import sys,os,re,json,collections,numpy as np
S=os.environ.get("SCANS","/root/scans"); G=collections.defaultdict(list); tot=0
for f in sys.argv[1:]:
    for l in open(f): t=l.split(); G[t[4]].append(tuple(map(int,t[:4])))
for ct,B in sorted(G.items(),key=lambda x:-len(x[1])):
    if not ct.startswith(S): continue
    n,lv=ct.split("/")[-2:]; J=ct+("/.zarray" if os.path.exists(ct+"/.zarray") else "/zarr.json"); B=np.array(sorted(set(B)))
    if not os.path.exists(J): print("no scan here:",n); continue
    sh=(np.array(json.load(open(J))["shape"])+127)//128; U=np.zeros(sh,bool); a=np.maximum(B[:,:3]-32,0)//128; e=np.minimum((B[:,:3]+B[:,3:4]+31)//128+1,sh)
    for p,q in zip(a,e): U[p[0]:q[0],p[1]:q[1],p[2]:q[2]]=True
    f=f"{S}/{n}.done" if lv=="0" else f"{S}/{n}.{lv}.done"; H=np.zeros(sh,bool); K=np.loadtxt(f,int,ndmin=2) if os.path.exists(f) else np.zeros((0,3),int); K=K[(K<sh).all(1)] if len(K) else K; H[tuple(K.T)]=True
    z=sum(os.lstat(d+"/"+x).st_blocks*512 for d,_,F in os.walk(ct) for x in F); m=z/len(K) if len(K) else 0   # (what the files take on the disk: shards are sparse files)
    miss=int((U&~H).sum()); tot+=miss*m; print("%-26s/%s %7d blocks  %7d chunks, %7d not here, %6.1f GB more%s; on the disk %6.1f GB, of it needed %6.1f"%(n[:26],lv,len(B),U.sum(),miss,miss*m/1e9,"" if z else " (size unknown)",len(K)*m/1e9,(U&H).sum()*m/1e9))
print("in all %.0f GB more"%(tot/1e9))
