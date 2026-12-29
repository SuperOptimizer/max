"""havit.py MIX.lst: is every chunk that a window's block can read at hand? The blocks' chunks of 128^3 (32 voxels of codec's margin round them) against what fetch.py wrote down (SCAN.done) and the plain zarrs' files; what is missing by scan, and its chunks into MISSING.tsv/.chunks
beside the list, for fetch.py (as it wants them: "aws:" before a plain scan). A missing chunk ends the trainer hours later ("corrupt stream"), so it is asked before every start. Each scan's form is printed; two forms in one folder, or a scan
over 3.5 um at a q over 2 (q 8 takes the ink's detail there), is refused. A scan of which nothing is at hand yet: the mirror is asked for its q, and a coarse one over q 2 goes on the list as the bucket's plain copy. The last line is HAVE ALL or the list may not run; exit 1"""
import sys,os,re,json,collections,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); from reserved import table; T=table(os.path.dirname(os.path.abspath(__file__))+"/../../data/reserved.tsv"); BAD=[]
S=os.environ.get("SCANS","/root/scans"); need=collections.defaultdict(set); no=collections.Counter()
LAB={v for l in open(sys.argv[1]) for v in l.split()[4:8] if v.startswith("/")}; GONE=sorted(v for v in LAB if ".zarr" not in v.split("/")[-2] and not v.startswith(S) and not any(os.path.exists(v+x) for x in ("/.zarray","/zarr.json")))
if GONE: print("NO LABELS OR MAPS HERE: "+" ".join(GONE)); sys.exit(1)   # (a missing label volume stopped the long run at its start)
import levels
if levels.main([sys.argv[1]]): print("REFUSED: labels not stretched"); sys.exit(1)
for l in open(sys.argv[1]):
    w=l.split(); o=np.array(w[:3],int); d=int(w[3]); a=(np.maximum(o-32,0))//128; e=(o+d+31)//128
    for z in range(a[0],e[0]+1):
        for y in range(a[1],e[1]+1):
            for x in range(a[2],e[2]+1): need[w[4]].add((z,y,x))
qof=lambda b: 0. if "vc-delta3d" in b else float(re.search(r'"q": *([0-9.]+)',b)[1])   # (the packed copies of the bucket are the raw scan)
pk=lambda n: "s3:" if n.endswith(".vcd3d.zarr") else ""
def ask(n,l):
    import urllib.request as u; i=n[:14]
    if i not in T: raise SystemExit(f"havit: {n} is not in data/reserved.tsv")
    import time
    for k in range(6):   # (the mirror answers 429 while a fetch runs beside)
        try: return u.urlopen(u.Request(("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/" if pk(n) else "https://dl.ash2txt.org/community-uploads/forrest/volcomp/")+f"{T[i][0]}/volumes/{n}/{l}/zarr.json",headers={"User-Agent":"Mozilla/5.0"}),timeout=60).read().decode()
        except u.HTTPError as e:
            if e.code!=429 or k==5: raise
            time.sleep(3+4*k)
os.makedirs(sys.argv[1]+".missing",exist_ok=True); out=[]
for p,K in need.items():
    n=p.split("/")[-2]
    if not p.startswith(S): print(n,"not a fetched scan,",len(K),"chunks: not asked"); continue
    lv=p.split("/")[-1]; f=f"{S}/{n}.done" if lv=="0" else f"{S}/{n}.{lv}.done"; H=set(map(tuple,np.loadtxt(f,int,ndmin=2).tolist())) if os.path.exists(f) else set(); J=p+("/.zarray" if os.path.exists(p+"/.zarray") else "/zarr.json"); um=float(re.search(r"-([0-9.]+)um",n)[1])*2**int(p.split("/")[-1])
    if os.path.exists(J): b=open(J).read(); pl=J.endswith(".zarray")
    else: b=ask(n,p.split("/")[-1]); pl=um>3.5 and p.split("/")[-1]=="0" and qof(b)>2
    m=json.loads(b); top=np.array(m["shape"]); K={k for k in K if (np.array(k)*128<top).all()}
    both=os.path.exists(p+"/.zarray") and os.path.exists(p+"/zarr.json"); M=sorted(K-H); q=0. if pl else qof(b)
    if both or (um>3.5 and q>2 and p.split("/")[-1]=="0"): BAD.append(n)
    print(f"{n[:24]} {'plain' if pl else 'volcomp q %g'%q}{' AND volcomp: TWO SCANS IN ONE FOLDER' if both else ''}{': REFUSED' if n in BAD else ''}: {len(K)} chunks, {len(M)} not fetched",M[:3])
    if M: g=f"{sys.argv[1]}.missing/{n[:14]}{'' if lv=='0' else '-'+lv}.chunks"; open(g,"w").write("".join("%d %d %d\n"%k for k in M)); i=n[:14]; out.append(("aws:" if pl else pk(n))+(T[i][0] if i in T else "?")+"/volumes/"+n+("" if lv=="0" else "@"+lv)+"\t"+os.path.abspath(g))
open(sys.argv[1]+".missing/list.tsv","w").write("\n".join(out)+"\n" if out else ""); print(f"REFUSED: {len(BAD)} scans in a form that may not be trained on" if BAD else "HAVE ALL" if not out else f"{len(out)} scans lack chunks"); sys.exit(bool(BAD or out))
