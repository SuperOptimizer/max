"""fardraw.py ID URL JOBS: on a rented machine, in a tree far.py brought (inkgen/atlas/{strips,new}, max-wt/..): all maps of a strip from its public folder URL/maps/ (NAMES: strips/ID/maps.txt, every one must be there and open), then the pictures of 50 cm, the overview, the grades and the small overview for sending; staged as strips/ID/up/{live,seg} the way they go to ash2txt. No login, no key"""
import sys,os,json,time,urllib.request,subprocess,shutil,glob,concurrent.futures as C
I,U,J=sys.argv[1],sys.argv[2].rstrip("/"),int(sys.argv[3]); H=os.path.expanduser("~"); os.chdir(H+"/inkgen/atlas"); D=f"strips/{I}/"; T0=time.time(); say=lambda *a:print("%5.0f"%(time.time()-T0),*a,flush=True)
import pyarrow.parquet as pq
N=open(D+"maps.txt").read().split(); os.makedirs(D+"maps",exist_ok=True)
def get(n):
    p=D+"maps/"+n
    if os.path.exists(p): return 0
    for t in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{U}/maps/{n}",headers={"User-Agent":"python"}),timeout=60) as r: b=r.read(); assert len(b)==int(r.headers["Content-Length"])
            open(p+".t","wb").write(b); pq.ParquetFile(p+".t").metadata; os.replace(p+".t",p); return len(b)
        except Exception as e: x=e; time.sleep(3*2**t)
    raise SystemExit(f"{n}: {type(x).__name__}")
with C.ThreadPoolExecutor(int(os.environ.get("GETS","2"))) as e: b=sum(e.map(get,N))   # (two connections to ash2txt: the rule of 30 December 2026)
say(len(N),"maps, %.2f GB"%(b/1e9)); Y=sys.executable; S=json.load(open(f"new/{I}/d/strip.json")); M=H+"/max-wt/atlas/tools/atlas/"; R=bool(S.get("reserved")); rows=str(max(4,round(S["w"]*8*S["um"]*1e-4/125)))
sys.path.insert(0,M); import fade; q=None if os.path.isdir(D+"maps-cut") else fade.main(D+"maps",D+"faded",J)   # (pieces that kept their rims are faded into their neighbours: no seams)
if q: k=sum(bool(fade.cols(f)) for f in glob.glob(D+"maps/*.parquet")); a,b=fade.jumps(D+"maps"),fade.jumps(D+"faded"); os.rename(D+"maps",D+"maps-cut"); os.rename(D+"faded",D+"maps"); say(f"FADED {q[0]} pieces, {k} of {len(N)} files with rims; step at the joins (beside them) "+", ".join(f"{c[:2]} {a[c][0]:.2f} -> {b[c][0]:.2f} ({b[c][1]:.2f})" for c in b))
if os.path.exists(D+"REGRADE"): import regrade; say("REGRADED: %.1f cm2 kept, %.1f cm2 cleared"%regrade.main(D+"maps",f"new/{I}/d/strip.json",f"new/{I}/s.g.u8",J))   # (read before the unwrap had passed its last check: ground marked there leaves the pictures)
def run(*a): r=subprocess.run([Y,*a],capture_output=True,text=True); (r.returncode and sys.exit(r.stderr[-1500:])); say(r.stdout.strip().split("\n")[-1][:200])
os.makedirs(D+"live/pictures",exist_ok=True); os.makedirs(D+"tmp",exist_ok=True); os.environ.update(NONPZ="1",JOBS=str(J))
r=lambda t:t.replace("ink-","ink-RESERVED-").replace("overview","overview-RESERVED") if R else t
run("strips/whole8.py",I,D+"live/overview.jpg","core",rows); run("strips/ovsend.py",I); run("strips/grades.py",I,D+"live/overview-grades.jpg",rows)
for k in ("live","seg"):   # the overview goes up first (30 December 2026)
    os.makedirs(D+"first/"+k,exist_ok=True); [os.path.exists(q:=D+f"first/{k}/"+r(f)) or os.link(D+"live/"+f,q) for f in ("overview.jpg","overview-grades.jpg")]
say("OVERVIEW")
run(M+"strippic.py",D+"maps",f"new/{I}/d/strip.json",D+"live/pictures","--strips",f"new/{I}/strips.tsv","--tmp",D+"tmp","--jobs",str(J))
shutil.rmtree(D+"up",True); os.makedirs(D+"up/live/pictures"); os.makedirs(D+"up/seg")
for f in sorted(glob.glob(D+"live/pictures/*.jpg")): t=r(os.path.basename(f)); os.link(f,D+"up/live/pictures/"+t); os.link(f,D+"up/seg/"+t)
for f in ("overview.jpg","overview-grades.jpg"): os.link(D+"live/"+f,D+"up/live/"+r(f)); os.link(D+"live/"+f,D+"up/seg/"+r(f))
say("DRAWN",len(glob.glob(D+"up/live/pictures/*.jpg")),"pictures, %.0f MB"%(sum(os.path.getsize(f) for f in glob.glob(D+"live/**/*.jpg",recursive=True))/1e6))
