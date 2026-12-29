"""listhead.py LIST JUDGES.npz: what a list of windows is made of, for the first lines of an arm's log: the share of each scroll, of each kind of label, and how near its windows come to every judge. (Written after a list had been called "without PHerc1447" that held 1,000 windows of it.)
listhead.py make JUDGES.npz NAME=PTS.npz@SCAN|NAME=WINDOWS.lst ..: the judges' places: a point file's P (voxels of the scan named by its first digits) in cells of 16 voxels, or a list's windows, by scan and by label volume, one judge for each scan.
The distance is from a window's cube to the nearest cell of the judge in the same scan or the same label volume, in mm; a judge on a scroll that the list holds only from another scan and another label volume: "not measured", never "far"."""
import sys,os,re,collections,numpy as np; from scipy.spatial import cKDTree
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/../.."); from reserved import table
C=16; ID=re.compile(r"(20\d{12})"); T=table(os.path.dirname(os.path.abspath(__file__))+"/../../../data/reserved.tsv")
vol=lambda p: p.rstrip("/").removesuffix("/0").split("/")[-1]
def scroll(sc,lab):   # the scan's scroll by data/reserved.tsv, else the name in the label volume's
    i=ID.search(sc); m=re.search(r"p(?:herc|aris)-?0*(\d+[a-z]*)",lab.lower()); return T[i[1]][0] if i and i[1] in T else "PHerc"+m[1].upper() if m else lab
def frames(l):   # (file, um, low, high) of a window in its scan's voxels and in its labels'
    t=l.split(); o=np.array(t[:3],float); d=float(t[3]); um=float(t[6]) if len(t)>6 else 2.4; r=[(ID.search(vol(t[4]))[1],um,o,o+d)]
    if len(t)==20: A=np.array(t[8:],float).reshape(3,4); p,q=A[:,:3]*o,A[:,:3]*(o+d); e=np.sqrt((A[:,:3]**2).sum(0)).mean(); r.append((vol(t[7]),um/e,A[:,3]+np.minimum(p,q).sum(1),A[:,3]+np.maximum(p,q).sum(1)))
    return r
if sys.argv[1]=="make":
    O={}
    for a in sys.argv[3:]:
        n,f=a.split("=",1); f,_,s=f.partition("@")
        if f.endswith(".npz"): O[f"{n}|{T[s][0]}|{s}"]=np.unique(np.floor(np.load(f)["P"]/C).astype(np.int32),axis=0)
        else:
            G=collections.defaultdict(set)
            for l in open(f):
                w=l.split(); s=scroll(vol(w[4]),vol(w[7]))
                for h,um,lo,hi in frames(l): G[f"{n}|{s}|{h}"].update(map(tuple,np.stack(np.meshgrid(*[np.arange(int(x//C),int(y//C)+1,2) for x,y in zip(lo,hi)],indexing="ij"),-1).reshape(-1,3)))
            for k,v in G.items(): O[k]=np.array(sorted(v),np.int32)
    np.savez_compressed(sys.argv[2],**O); print({k:len(v) for k,v in O.items()}); sys.exit()
L=[l for l in open(sys.argv[1]) if l.strip()]; J=np.load(sys.argv[2]); S=[scroll(vol(l.split()[4]),vol(l.split()[7])) for l in L]
def kind(l):
    v=vol(l.split()[7]); return "our readers on strips" if re.match(r"PHerc\d+-z|ens-",v) else "ATLAS patches" if v.startswith("atlas-") else "other label volumes (hand, published): "+re.sub(r"-z\d+.*","",v)
n=len(L); say=lambda c: ", ".join(f"{k} {v} ({v/n:.3f})" for k,v in c.most_common()); print(f"LIST {sys.argv[1]}: {n} windows, {len(set(L))} places; scrolls: {say(collections.Counter(S))}"); print("LIST labels: "+say(collections.Counter(map(kind,L))))
F=collections.defaultdict(list)
for i,l in enumerate(L):
    for h,um,lo,hi in frames(l): F[h].append((i,um,lo,hi))
R=collections.defaultdict(dict); who={}
for k in J.files:
    name,sc,h=k.split("|"); who[name,sc]=1
    if h not in F: continue
    E=cKDTree((J[k]+.5)*C); g=np.stack(np.meshgrid(*[np.linspace(0,1,7)]*3,indexing="ij"),-1).reshape(-1,3); I,U,A,B=[np.array(x) for x in zip(*F[h])]
    for c in range(0,len(I),500):   # (the cube as 7^3 places of itself: right to a twelfth of its side, some .2 mm)
        q=A[c:c+500,None]+g*(B-A)[c:c+500,None]; d=E.query(q.reshape(-1,3),workers=-1)[0].reshape(-1,len(g)).min(1)*U[c:c+500]/1000
        for i,x in zip(I[c:c+500],d): R[name,sc][i]=min(x,R[name,sc].get(i,1e9))
for name,sc in who:
    k=sum(s==sc for s in S); v=np.array(sorted(R[name,sc].values())) if (name,sc) in R else np.zeros(0)
    print(f"LIST judge {name} ({sc}): "+("the list holds nothing of this scroll" if not k else f"{k} windows of this scroll, "+(f"NOT MEASURED for {k-len(v)} (other scan and labels)" if len(v)<k else "all measured")+(f"; nearest {v[0]:.1f} mm, median {np.median(v):.1f}, within 2.5 mm {(v<2.5).sum()}, within 5 mm {(v<5).sum()}" if len(v) else "")))
