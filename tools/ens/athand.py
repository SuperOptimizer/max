"""athand.py IN.tsv OUT.tsv SCAN ..: of the pieces that read one of these scans (its first 14 digits) only those stay whose chunks are all on the disk (fetch.py's SCAN.done); all others pass. For the later parts of a long run: new ground of a whole scroll at 2.4 um fills the disk (PHercParis3: 29 GB a part of 3,300 crops), and what is at hand has been seen once at most. PASS: a file of pieces (their lines) that stay all the same: new ground of such a scroll, fetched for this part (freshground.py)"""
import sys,os,glob,collections,numpy as np
S=os.environ.get("SCANS","/root/scans"); G={}; PASS=set(open(os.environ["PASS"]).read().split("\n"))-{""} if os.path.exists(os.environ.get("PASS","")) else set()
for s in sys.argv[3:]:
    a=np.concatenate([np.loadtxt(f,np.int32,ndmin=2) for f in glob.glob(f"{S}/{s}*.zarr.done")]); g=np.zeros(a.max(0)+2,bool); g[tuple(a.T)]=True; G[s]=g
n=collections.Counter(); o=open(sys.argv[2]+".t","w")
for l in open(sys.argv[1]):
    w=l.split("\t")[4].split(); s=w[4].split("/scans/")[1][:14] if "/scans/" in w[4] else ""
    if s in G:
        p=np.array(w[:3],int); d=int(w[3]); a=np.maximum(p-32,0)//128; e=(p+d+31)//128+1; g=G[s]; k=(e<=g.shape).all() and g[tuple(slice(*x) for x in zip(a,e))].all() or l.rstrip("\n").split("\t")[4] in PASS; n[s,"stay" if k else "go"]+=1
        if not k: continue
    o.write(l)
o.close(); os.replace(sys.argv[2]+".t",sys.argv[2]); print("at hand:",dict(n))
