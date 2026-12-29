"""judge.py ID A B [CM2]: ground right below a prize papyrus' bar (A <= z < B, B its bar) out of its whole strip (strips/ID, ID with R), as boxes whose labels are for judging nets and never taught (strip.py --judge): new/IDJ. CM2: boxes drawn by lot until they hold so much ground (0: all). Slips of the count (~/wsmfast/contest/flat/ID-flat.tsv) and 2 mm round each jump stay unknown in the labels"""
import os,sys; sys.path.insert(0,os.path.expanduser("~").replace(chr(92),"/")+"/max-wt/atlas/tools/atlas/way"); from way import *
i,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); want=float(sys.argv[4]) if len(sys.argv)>4 else 0; import numpy as np
J=spec(i); assert J["R"] and J["bar"]==b; o=i[:-1]+"J"; N="new/"+o; [os.makedirs(p,exist_ok=True) for p in (N+"/in",N+"/pub/boxes",f"strips/{o}")]
if not os.path.exists(N+"/s.txt"):
    F=[l.split("\t") for l in open(f"new/{i}/files.tsv").read().splitlines()]; H={c[0]:next(x for x in c if re.fullmatch("[0-9a-f]{64}",x)) for c in F if c[0].startswith("map/unroll.map")}
    with open(N+"/unroll.map","wb") as g:
        for f in sorted(H): p=N+"/in/p"; get(J["url"]+"/"+f,p); d=open(p,"rb").read(); assert hashlib.sha256(d).hexdigest()==H[f],f; g.write(d); os.remove(p)
    run(M+"unmap.py","unroll.map","s","6",cwd=N); os.remove(N+"/unroll.map"); say("map here",open(N+"/s.txt").read().strip())
    for q in ("kind","sup","two","ct","sure"): os.path.exists(f"{N}/s.{q}.u8") and os.remove(f"{N}/s.{q}.u8")
L=[l.rstrip("\n").split("\t") for l in open(f"{HOME}/wsmfast/contest/flat/{i}-flat.tsv")]; K=[L[0].index(k) for k in ("z0","y0","x0","z1","y1","x1")]; S=[]; m=2000/J["um"]+8
for c in L[1:]:
    v=[float(c[k]) for k in K]; x="zyx".index(c[0]); p=float(c[1]); v[x]=max(v[x],p-m); v[x+3]=min(v[x+3],p+m)
    if v[3]>a and v[0]<b: S.append(v)
json.dump(S,open(f"strips/{o}/hold.json","w")); w=int(open(N+"/s.txt").read().split()[1]); sys.path.insert(0,M+"way"); from way import copy; A=[J["scroll"],copy(J["scan"]),J["um"],"--core","-n","--judge",f"{a}:{b}","--holdbox",os.path.abspath(f"strips/{o}/hold.json")]
if J.get("leave"): A+=["--leave",",".join(f"{p}:{w if q<0 else q}" for p,q in J["leave"])]
if os.path.exists(N+"/s.air.u8"): A+=["--blank","s.air.u8"]
say(len(S),"boxes of slips in the slab"); say(run(M+"strip.py","s","d",*A,cwd=N)); P=json.load(open(N+"/d/plan.json")); G={}
for c in P: G[c["box"]]=G.get(c["box"],0)+sum(t["a"] for t in c["t"])*(80/92)**2
O=np.random.default_rng(1).permutation(sorted(G)).tolist(); keep=[]; s=0
for k in O:
    if want and s>=want: break
    if G[k]>=2: keep.append(k); s+=G[k]
P=[c for c in P if c["box"] in keep]; json.dump(P,open(N+"/d/plan.json","w")); say(len(G),"boxes in all with %.0f cm2;"%sum(G.values()),len(keep),"drawn, %.0f cm2,"%s,len(P),"chunks")
air=json.loads(np.load(sorted(glob.glob(f"new/{i}/pub/boxes/*.npz"))[0])["strip"].tobytes())["air"][J["scroll"]]; say(run(M+"boxes.py",N+"/d",N+"/pub/boxes",air,"file:///root/atlas/priv-"+o+"/boxes")); os.replace(N+"/pub/pieces.txt",N+"/pieces.txt")
with tarfile.open(N+"/priv.tar","w") as t: [t.add(f,"boxes/"+os.path.basename(f),filter=lambda m: (setattr(m,"uid",0),setattr(m,"gid",0),setattr(m,"uname",""),setattr(m,"gname",""),m)[-1]) for f in sorted(glob.glob(N+"/pub/boxes/*.npz"))]
say("air",air,"; tar",os.path.getsize(N+"/priv.tar"),hashlib.sha256(open(N+"/priv.tar","rb").read()).hexdigest()); [os.remove(p) for p in glob.glob(N+"/s.*.*") if not p.endswith(".txt")]
