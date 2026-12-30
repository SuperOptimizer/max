"""remote.py N JOB FOLDER HOST PORT [--dry]: the finished boxes of JOB that are not public yet go from the store to ash2txt over a verified machine (storepub.py there in /root/a80a), in batches of at most 12, new links each time; PART=maps in the environment: only the maps, PART=volumes: the volumes of boxes whose maps are public (ledger vsent.txt); two runs may work side by side: each takes a box off the shared list (strips/N/taken/, a file a box) before it sends it, and has names of its own for half-sent files (SIDE); strips/N/{area.json,volumes.txt,maps.txt} are kept up. Links and the login go over ssh's stdin only"""
import os; HOME=os.path.expanduser("~").replace(chr(92),"/")
import json,os,subprocess,sys
N,JOB,F,H,P=sys.argv[1:6]; B=HOME+"/inkgen/atlas/"; D=B+"strips/"+N+"/"; Y=B+"venv/Scripts/python.exe"
rd=lambda f:set(open(D+f).read().split()) if os.path.exists(D+f) else set()
sys.path.insert(0,HOME+"/max-wt/spot/tools/rent"); import spot; from concurrent.futures import ThreadPoolExecutor
ST=getattr(spot,"ST",None) or spot.Store()
def links():   # the list once a round, signed links only for the boxes that go next (28 December: a link takes seconds on the laptop's line)
    return [dict(path=p,sha256=f[0],size=f[1]) for p,f in ST.tree(JOB+"/out").items() if p.endswith(".tar.zst")]
bad={}; ROUND=0; SIDE="."+os.environ.get("SIDE","b" if os.environ.get("BACK") else "a"); PART=os.environ.get("PART",""); assert PART in ("","maps","volumes"); LED="vsent.txt" if PART=="volumes" else "sent.txt"; T=D+("taken-v/" if PART=="volumes" else "taken/"); os.makedirs(T,exist_ok=True); STALE=1200; MINE=set()
import time,contextlib
def take(p):   # the box p is ours from now on: True; another run has it: False. A box taken more than 20 minutes ago whose run says nothing any more is free again
    f=T+p
    for _ in 0,1:
        try: h=os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.write(h,f"{os.getpid()} {SIDE}".encode()); os.close(h); MINE.add(p); return True
        except FileExistsError:
            try:
                if time.time()-os.path.getmtime(f)<STALE: return False
                os.replace(f,g:=f"{f}.{os.getpid()}.old"); os.remove(g)   # (only one of two can move it away)
            except OSError: return False
    return False
def give(p):
    if p in MINE:
        MINE.discard(p)
        with contextlib.suppress(OSError):
            if open(T+p).read()==f"{os.getpid()} {SIDE}": os.remove(T+p)   # (not another's, who took it over)
@contextlib.contextmanager
def alone():   # area.json is read, changed and written: one run at a time
    f=D+"area.lock"
    for k in range(600):
        try: os.close(os.open(f,os.O_CREAT|os.O_EXCL)); break
        except (FileExistsError,PermissionError):
            with contextlib.suppress(OSError):
                if time.time()-os.path.getmtime(f)>60: os.remove(f)
            time.sleep(.1)
    try: yield
    finally:
        with contextlib.suppress(OSError): os.remove(f)
name=lambda l:os.path.basename(l["path"])[:-8]
while 1:
    if not os.path.exists(D+"GO"): sys.exit("NOT LOOKED AT "+N+": maps and volumes stay in the private store until strips/"+N+"/GO is there (28 December 2026)")
    if os.path.exists(D+"HOLD"): sys.exit("HELD "+N+": "+open(D+"HOLD").read().strip())   # nothing of this strip goes up until the file is gone
    V=rd("volumes.txt"); L=[l for l in links() if (b:=os.path.basename(l["path"])[:-8].split("-",1)[1]+".tar") not in V and os.path.basename(l["path"])[:-8] not in rd(LED) and (PART!="volumes" or os.path.basename(l["path"])[:-8] in rd("sent.txt")) and bad.get(l["path"],0)<2]
    if os.environ.get("BACK"): L=L[::-1]   # (a second run beside the first begins at the other end)
    print(len(L),"boxes to go, %.1f GB"%(sum(l["size"] for l in L)/1e9),flush=True)
    if not L or "--dry" in sys.argv: break
    if ROUND and len(L)<6: print("a few that came meanwhile wait for the next round",flush=True); break   # (one by one they held the other strips up for minutes)
    ROUND+=1
    n=min(12,max(6,(len(L)+1)//2)); G=[]   # (six go up side by side: one at a time a big box took 100 s of its own)
    for l in L:
        if len(G)==n: break
        if take(name(l)):
            if name(l) in rd(LED): give(name(l))   # (sent by the other run since the list was read)
            else: G.append(l)
    if not G: print("the rest is with the other run",flush=True); break
    L=G
    with ThreadPoolExecutor(8) as ex: [l.__setitem__("url",u) for l,u in zip(L,ex.map(lambda l:ST.link(l["path"]),L))]
    q=subprocess.Popen(["ssh","-p",P,"-i",os.path.expanduser("~/.ssh/id_ed25519"),"-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","HostKeyAlias="+os.environ["ALIAS"],"-o","UserKnownHostsFile="+HOME+"/win/spot/known-"+os.environ["ALIAS"],"-o","ServerAliveInterval=20","root@"+H,"cd /root/a80a && exec nice v/bin/python -u storepub.py "+os.environ.get("TD","t")+" -n "+os.environ.get("N","4")+" -f "+os.environ.get("FETCH","4")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True); q.stdin.write(json.dumps({"folder":F,"held":bool(json.load(open(D+"spec.json")).get("top")),"side":SIDE,"only":PART,"links":L})+"\n"); q.stdin.write(open(os.path.expanduser("~/ash2txt")).read()); q.stdin.close(); seen=set()
    for l in q.stdout:
        if not l.startswith("{"): print(l.strip()[:200],flush=True); continue
        r=json.loads(l); seen.add(r["piece"]); [os.utime(T+p) for p in list(MINE) if os.path.exists(T+p)]   # (we live)
        if not r["ok"]: print("FAULT",r["piece"],r.get("why"),flush=True); [bad.__setitem__(x["path"],bad.get(x["path"],0)+1) for x in L if name(x)==r["piece"]]; give(r["piece"]); continue
        with alone():
            A=json.load(open(D+"area.json")) if os.path.exists(D+"area.json") else {}; A.update({k:[n,s*(9.362e-4)**2] for k,(n,s) in r["maps"].items()}); json.dump(A,open(D+"area.json","w")); open(D+"maps.txt","a",newline="\n").write("".join(k+"\n" for k in r["maps"] if k not in rd("maps.txt")))
            if r["volume"]: open(D+"volumes.txt","a",newline="\n").write(r["volume"]+"\n")
            open(D+LED,"a",newline="\n").write(r["piece"]+"\n")   # (a reserved part has no volume; vsent.txt: the volumes of a strip whose maps went first)
        give(r["piece"])
        print(r["piece"],len(r["maps"]),"maps %.2f GB"%(r["bytes"]/1e9),flush=True)
    q.wait()
    for l in L:
        if name(l) not in seen: bad[l["path"]]=bad.get(l["path"],0)+1; give(name(l))
print("REMOTE DONE",N,len(rd("volumes.txt")),"volumes public; faults:",sorted(k for k,v in bad.items() if v))
