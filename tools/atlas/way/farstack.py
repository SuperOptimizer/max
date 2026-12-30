"""farstack.py in ID SCROLL VOLUME UM SET STOP [NOTE] | list ID STOP | out ID | seg ID (out's last step alone): loose sheets (max-sheets-*) through the three nets without the laptop's line: the sheets are fetched, laid side by side and planned (stackin.py) on a verified laying machine, the box files go to ash2txt from there, at home only the air threshold is measured on 60 small pieces and the job is listed (pIDink, whole at once: a loose piece is small). out: when the job has read all, the maps go from the store to the same machine, are laid back sheet by sheet (stackout.py) and published; home come the two overviews, which also go to the unwrap's own folder ink/reader-v3-v4-studio/.
NOTE: a line for the README, such as that nobody may train on the piece. The machine keeps its folder /root/a80a/stack/ID until out is done.
In the environment: LEVEL, SCANBASE, ROT and FACE as stackin.py takes them (kept in spec.json); WHY: the README's sentences on why only that face was read. FACE=core with GROUND too: the sheets of a rolled scroll, read on the face towards its core; GROUND: what is new about them for the nets"""
import sys,os,json,io,re,time,shutil,tarfile,subprocess,zstandard
H=os.path.expanduser("~").replace(chr(92),"/"); T=H+"/max-wt/atlas/tools/atlas/"; os.chdir(H+"/inkgen/atlas"); sys.path[:0]=["strips",T+"way"]; import far; from words import words; say=lambda *a:print(time.strftime("%H:%M",time.gmtime()),*a,flush=True); A="inkgen/atlas/"; X="max-wt/atlas/tools/atlas/"
def machine(i):
    f=f"strips/{i}/machine"
    if os.path.exists(f): n=open(f).read().strip(); return next(m for m in far.machines() if m[0]==n)
    on1=open("strips/DRAW-ON").read().strip() if os.path.exists("strips/DRAW-ON") else "max-spot-lay2"; m=next((m for m in far.machines() if m[0].startswith(on1)),None) or far.ready(12); open(f,"w").write(m[0]); return m
def files(m,i,L):
    b=io.BytesIO(); me=os.path.basename(H)
    with zstandard.ZstdCompressor(level=9).stream_writer(b,closefd=False) as z, tarfile.open(fileobj=z,mode="w|") as t:
        for n,p in L: s=open(p,encoding="utf8").read().replace('ImageFont.truetype("C:/Windows/Fonts/arial.ttf",26)','ImageFont.load_default(26)'); assert me not in s,p; d=s.encode(); q=tarfile.TarInfo(n); q.size=len(d); t.addfile(q,io.BytesIO(d))
    far.put(m,f"/root/a80a/stack/{i}",b.getvalue())
def on(m,i,c,**k):
    R=f"/root/a80a/stack/{i}"; r=subprocess.run(far.ssh(m)+[f"cd {R}/{A} && export HOME={R} OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && "+c],capture_output=True,**({} if "input" in k or "stdin" in k else {"stdin":subprocess.DEVNULL}),**k)
    if r.returncode: raise SystemExit(f"on {m[0]}: "+r.stdout.decode(errors="replace")[-600:]+r.stderr.decode(errors="replace")[-1200:])
    return r.stdout
PY="nice -n 19 /root/a80a/v/bin/python -u "
def come(i,SC,VOL,UM,SET,stop,note=""):
    D=f"strips/{i}/"; os.makedirs(D,exist_ok=True); assert not os.path.exists(D+"spec.json"),"there already"; m=machine(i); say("planned on",m[0]); arg=f"{i} {SC} {VOL} {UM} {SET}"; V=" ".join(f"{k}={os.environ[k]}" for k in ("LEVEL","SCANBASE","ROT","FACE","BOXDIR") if os.environ.get(k)); assert not re.search(r"[^\w ./:=-]",V),V; assert not os.environ.get("FACE") or os.environ.get("WHY")
    files(m,i,[(X+f,T+f) for f in ("strip.py","patch.py","boxes.py","pub.py")]+[(A+"strips/"+f,T+"way/"+f) for f in ("stackin.py","stackout.py")])
    say(on(m,i,f"mkdir -p strips/{i} && {V} FAR=1 {PY}strips/stackin.py {arg}").decode().strip()[-900:]); open(D+"bits.npz","wb").write(on(m,i,f"cat new/{i}/bits.npz"))
    r=subprocess.run([sys.executable,"new/airt.py",D+"bits.npz","60",D+"air"],capture_output=True,text=True,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")); assert r.returncode==0,r.stderr[-900:]; say(r.stdout.strip()[-300:]); air=int(re.search(r"Otsu (\d+)",r.stdout).group(1)); shutil.rmtree(D+"air")
    say(on(m,i,f"{V} FAR=2 AIR={air} {PY}strips/stackin.py {arg} && rm new/{i}/in/*.tif").decode().strip()[-300:]); S=json.loads(on(m,i,f"cat strips/{i}/spec.json")); note and S.update(note=note); os.environ.get("WHY") and S.update(why=os.environ["WHY"]); os.environ.get("GROUND") and S.update(ground=os.environ["GROUND"]); on(m,i,f"cat > strips/{i}/spec.json",input=json.dumps(S,indent=1).encode())
    with open(H+"/ash2txt","rb") as k: l=on(m,i,f"{PY}{'$HOME/'+X}pub.py new/{i}/pub {S['maps']} -n 3 --readall --grow README.md",stdin=k).decode().strip().split("\n")[-1]
    say(l[-300:]); assert l.startswith("PUBLISHED") and " 0 faults" in l
    json.dump(S,open(D+"spec.json","w"),indent=1); lists(i,stop)
def lists(i,stop):
    m=machine(i); L=on(m,i,f"cat new/{i}/pieces.txt").decode(); P=json.loads(on(m,i,f"cat new/{i}/d/plan.json")); n=len(L.splitlines()); ch=sum(int(l.split("\t")[2]) for l in L.splitlines()); pcs=sum(len(c["t"]) for c in P); one=json.load(open(f"strips/{i}/spec.json")).get("face"); cost=pcs*(1e-4 if one else 1.9e-4); say(n,"boxes",ch,"chunks",pcs,"pieces,","one side" if one else "both sides","; reckoned $%.2f"%cost); assert cost<=float(stop),"above the stop"
    I=H+"/win/spot/in/"; N="p"+i.lower()+"ink"; K=json.load(open(I+"p0608pink.json")); ink=json.load(open(I+"p0846bink.json")); new=next(f for f in ink["files"] if f.get("store","").endswith("ink20.tgz")); one and K["env"].update(ONESIDE="1",BOTH=""); K["env"].update(STREAMS="4"); K["files"]=[new if f.get("store","").endswith("ink12.tgz") else f for f in K["files"]]
    K.update(name=N,dollars=round(min(float(stop),max(.4,cost*1.25)),2),rank=float(os.environ.get("RANK","1.8")),cards=max(1,min(int(os.environ.get("CARDS","8")),ch//12)),end=time.strftime("%Y-%m-%dT%H:%MZ",time.gmtime(time.time()+40*3600))); json.dump(K,open(f"{I}{N}.json","w",newline="\n"),indent=1); open(f"{I}{N}.txt","w",newline="\n").write(L)
    S=[sys.executable,H+"/max-wt/spot/tools/rent/spot.py"]; r=subprocess.run([*S,"look",f"{I}{N}.json"],capture_output=True,text=True); say("look:",r.returncode,r.stdout[-200:]); assert r.returncode==0,"the look found something"; print(subprocess.run([*S,"add",f"{I}{N}.json",f"{I}{N}.txt"],capture_output=True,text=True).stdout[-400:]); say("LISTED",N)
GET="""import sys,json,io,os,hashlib,tarfile,urllib.request,zstandard
from concurrent.futures import ThreadPoolExecutor
L=json.load(sys.stdin); d=sys.argv[1]; os.makedirs(d,exist_ok=True)
def one(f):
    for t in range(6):
        try: b=urllib.request.urlopen(f["url"],timeout=120).read()
        except OSError: continue
        if hashlib.sha256(b).hexdigest()==f["sha256"]: break
    else: return 0
    for m in (T:=tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(b)),mode="r|")):
        k=os.path.basename(m.name)
        if m.isfile() and k.endswith(".parquet"): open(d+"/"+k,"wb").write(T.extractfile(m).read())
    return 1
with ThreadPoolExecutor(6) as e: print("MAPS OF",sum(e.map(one,L)),"BOXES")
"""
def go(i):
    D=f"strips/{i}/"; S=json.load(open(D+"spec.json")); m=machine(i); N="p"+i.lower()+"ink"; sys.path.insert(0,H+"/max-wt/spot/tools/rent"); import spot; from concurrent.futures import ThreadPoolExecutor
    n=len(open(f"{H}/win/spot/in/{N}.txt").read().splitlines()); st=getattr(spot,"ST",None) or spot.Store(); Q=[(p,f) for p,f in st.tree(N+"/out").items() if p.endswith(".tar.zst")]; assert len(Q)==n,f"{len(Q)} of {n} boxes in the store"
    with ThreadPoolExecutor(6) as ex: L=list(ex.map(lambda q:dict(url=st.link(q[0]),sha256=q[1][0]),Q))
    S["trained"]=json.load(open("strips/extra.json",encoding="utf8")).get(S["scroll"],{}).get("trained",""); json.dump(S,open(D+"spec.json","w"),indent=1); files(m,i,[(A+"strips/stackout.py",T+"way/stackout.py"),(A+f"strips/{i}/spec.json",D+"spec.json")]); on(m,i,"cat > get.py",input=GET.encode()); o=on(m,i,f"{PY}get.py strips/{i}/maps",input=json.dumps(L).encode()).decode().strip(); say(o); assert o==f"MAPS OF {n} BOXES"
    with open(H+"/ash2txt","rb") as k: o=on(m,i,f"{PY}strips/stackout.py {i} -pub",stdin=k).decode().strip()
    say(o[-900:]); assert "PUBLISHED" in o and " 0 faults" in o; seg(i)
def seg(i):
    D=f"strips/{i}/"; S=json.load(open(D+"spec.json")); m=machine(i); os.makedirs(D+"segink",exist_ok=True)
    C=S.get("face")=="core"
    for f in ("overview.jpg",) if C else ("overview-large-y.jpg","overview-small-y.jpg")[:1 if S.get("face") else 2]: open(D+"segink/"+f,"wb").write(on(m,i,f"cat new/{i}/out/{f}"))
    s=open("strips/0608p/segink/README.md",encoding="utf8").read(); k=len(on(m,i,f"cat new/{i}/blocks.tsv").decode().strip().split("\n"))-1
    T5=("\n- "+S["trained"]) if S.get("trained") else ""
    for a,b in (("of PHerc0608p.","of "+S["scroll"]+"."),("all 137 sheets",f"all {k} sheets"),("reader-v3-v4-studio-max-sheets-20261228","reader-v3-v4-studio-"+S["set"]),("PHerc0608p/representations",S["scroll"]+"/representations"),("- A stack of loose layers like this one is new ground for the nets: as far as we know nobody has tried them on such before. Where all three agree most, the marks mostly lie at rims, breaks and joints of the sheets.","- Loose sheets in a stack are not what these nets were made for: nothing shows how far their answers can be trusted here."+T5+("\n- "+S["note"] if S.get("note") else ""))): assert a in s,a; s=s.replace(a,b)
    
    if S.get("face"):
        for a,b in ((" `overview-small-y.jpg`: the face towards small y. Each face as someone before it sees it,"," Seen as someone before it sees it,"),("- Which face is written has not been settled.","- Only this face was read. "+S["why"]),("each net and each face on its own","each net on its own")): assert a in s,a; s=s.replace(a,b)
    if C:
        for a,b in (("`overview-large-y.jpg`","`overview.jpg`"),("the face towards large y of the scan.","the face towards the scroll's core."),("Seen as someone before it sees it,","Seen as someone at the core sees it,"),("- Loose sheets in a stack are not what these nets were made for: nothing shows how far their answers can be trusted here.","- "+S["ground"][0].upper()+S["ground"][1:])): assert a in s,a; s=s.replace(a,b)
    s=words(s,S["scroll"]); assert "0608" not in s and "20261228/" not in s; open(D+"segink/README.md","w",encoding="utf8",newline="\n").write(s); r=subprocess.run(["sh","new/up.sh",D+"segink",f"{S['scroll']}/segments/{S['set']}/ink/reader-v3-v4-studio","--grow","README.md"],capture_output=True,text=True); say(r.stdout.strip()[-200:]); say("DONE",i,"; to clear on the machine: stack/"+i)
if __name__=="__main__": {"in":come,"list":lists,"out":go,"seg":seg}[sys.argv[1]](*sys.argv[2:])
