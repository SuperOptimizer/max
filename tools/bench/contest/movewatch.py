"""movewatch.py KIT [IN]: takes laid strips on to their written face by itself, on a rented machine, as their kits come (docs/fibre.md, 15). Runs in its work folder until a file STOP lies there.
Kits: folders IN/NAME (/root/in) as moveline.sh describes them, whole once sums.txt is there and right. In the order in which they came, reserved thirds last; a file ORDER in the work folder (a name a line) goes before that, a file SKIP names those to leave alone (so does a file NOT-FOR-THE-MOVER in the kit itself), a file TOP those whose lower part has its ink already: there only the reserved third moves (topthird.py).
AT (2) programs compute at once: the first strip in the line gets the free places, up to EACH (2) programs on one strip (those after the first: HELP in tools/onface.py), what is left over goes to the next. A strip on its last look (geocheck over the whole, 6 to 15 GB) holds no place any more, unless LASTHOLDS is set, for machines short of memory.
A strip that is through is judged by movepass.py: out/NAME/PASSED or out/NAME/HELD. One that fails is taken up again where it stopped, twice at most, then out/NAME/FAILED. SHARE (""): a command before each program ("python3 /root/bin/share.py 24"). GB (8), THREADS (24), JOBS (6), STRETCH (14336). Says what it does in watch.log."""
import sys,os,re,math,time,json,shutil,subprocess as sp
K=os.path.abspath(sys.argv[1]); IN=sys.argv[2] if len(sys.argv)>2 else "/root/in"; E=os.environ; AT=int(E.get("AT","2")); EACH=int(E.get("EACH","2")); SHARE=E.get("SHARE","").split(); H=os.getcwd(); PY=sys.executable; P={}; T={}; U={}; seen={}
def say(*a): t=time.strftime("%H:%M:%S ",time.gmtime())+" ".join(map(str,a)); print(t,flush=True); open("watch.log","a").write(t+"\n")
def lines(f): return [l.strip() for l in open(f) if l.strip()] if os.path.exists(f) else []
there=os.path.exists
def whole(n):   # a kit counts once its sums are right; asked again only when sums.txt changes
    f=f"{IN}/{n}/sums.txt"
    if not (there(f) and there(f"{IN}/{n}/s.g0pre.u8.zst")): return False
    t=os.path.getmtime(f)
    if seen.get(n,(0,0))[0]!=t or not seen[n][1] and time.time()-seen[n][2]>60: seen[n]=(t,sp.run(["sha256sum","-c","sums.txt"],cwd=f"{IN}/{n}",stdout=sp.DEVNULL,stderr=sp.DEVNULL).returncode==0,time.time())
    return seen[n][1]
def ready(n):   # the kit as onface.py reads it; made beside the kit, nothing in it changes
    if there(f"in/{n}/ready"): return
    D=f"{IN}/{n}"; os.makedirs(f"in/{n}/map",exist_ok=True); L=lambda a,b: (os.path.lexists(b) and os.remove(b),os.symlink(a,b)); L(D+"/unroll.map",f"in/{n}/map/unroll.map"); shutil.copy(D+"/s.centre.txt",f"in/{n}/centre-line-z-y-x.txt"); sp.run([PY,K+"/tools/bench/fib/takemap.py",f"in/{n}",f"in/{n}/s"],check=True,stdout=open(f"in/{n}/get.log","w"),stderr=sp.STDOUT)
    for e in ("hold","sure"): there(f"in/{n}/s.{e}.u8") and os.remove(f"in/{n}/s.{e}.u8")
    for e,o in (*((e,e) for e in ("ct","rim","imp","kind","air")),("g0","g"),("g0pre","pre")):
        if e=="rim" and not there(f"{D}/s.rim.u8.zst"): h,w=map(int,open(D+"/s.txt").read().split()[:2]); open(f"in/{n}/s.rim.u8","wb").truncate(h*w); say(n,"no layer rim in the kit: no step of the turn's number is known on it")   # (made from a public map)
        else: sp.run(["zstd","-d","-q","-f",f"{D}/s.{e}.u8.zst","-o",f"in/{n}/s.{o}.u8"],check=True)
    L(D+"/thick.f4",f"in/{n}/thick.f4")
    if there(D+"/pre-not-exact"): import numpy as np; i=np.fromfile(f"in/{n}/s.imp.u8","u1"); p=np.memmap(f"in/{n}/s.pre.u8","u1","r+"); p[(i>0)&(p[:]==3)]=2; p.flush()
    if n in lines("TOP"): say(n,sp.run([PY,K+"/tools/bench/contest/topthird.py","crop",f"in/{n}",scan(n)[0]],check=True,stdout=sp.PIPE,text=True).stdout.strip())
    open(f"in/{n}/ready","w").close()
def scan(n):   # the scan's level is the one the strip's voxel belongs to: PHercMANB, laid at 9.596 um on a scan of 2.399, is level 2, whatever strip.json calls it
    j=json.load(open(f"{IN}/{n}/strip.json")); u=re.sub(r"/\d+$","",j["scan"].rstrip("/")); m=re.search(r"-([\d.]+)um-",u); q=float(j["um"])/float(m[1]) if m else 1.; l=round(math.log2(q)); assert abs(q/2**l-1)<.02 and l>=0,(u,j["um"]); return f"{u}/{l}",str(j["um"])
def start(n,help_=""):
    u,um=scan(n); D=f"{IN}/{n}"; e={**E,"NAME":"PHerc"+n if n[0].isdigit() else n,"UM":um,"STRETCH":E.get("STRETCH","14336"),"THREADS":E.get("THREADS","24"),"JOBS":E.get("JOBS","6"),"GB":E.get("GB","8"),"BEFORE":"laid afresh","THICK":f"in/{n}/thick.f4","OMP_NUM_THREADS":"1"}
    if there(D+"/case.json") and there(D+"/slant.json"):
        e["LIKE"]=D
        if there(f"in/{n}/crop.json"):   # (the kit's bounds, but the thickness on the rows cut out)
            L=os.path.abspath(f"in/{n}/like"); os.makedirs(L,exist_ok=True); e["LIKE"]=L; [os.path.exists(L+"/"+f) or os.symlink(D+"/"+f,L+"/"+f) for f in ("scan.json","thick.json","slant.json","case.json")]; os.path.exists(L+"/thick.f4") or os.symlink(os.path.abspath(f"in/{n}/thick.f4"),L+"/thick.f4")
    if help_: e["HELP"]="1"
    if "RESERVED" in n: e["RESERVED"]="1"
    f=open(f"g-{n}{'.'+help_ if help_ else ''}.log","a"); return sp.Popen(["nice","-n","19",*SHARE,PY,"-u",K+"/tools/onface.py",f"in/{n}/s",f"out/{n}",u,f"in/{n}/centre-line-z-y-x.txt"],env=e,stdout=f,stderr=sp.STDOUT,start_new_session=True)
def note(n): W=f"out/{n}/work"; F=os.listdir(W) if there(W) else []; g=lambda e: {f[:4] for f in F if f.endswith("."+e)}; return g("done")|g("ready"),g("run")
class Old:   # a program an earlier watch started
    def __init__(s,p): s.pid=p; s.returncode="(an earlier watch's)"
    def poll(s): return None if there(f"/proc/{s.pid}") else 0
def helper(q): return next(k for k in ("helper",*(f"helper{i}" for i in range(2,99))) if k not in q)   # a free name for one more
def adopt():
    for p in filter(str.isdigit,os.listdir("/proc")):
        try: c=open(f"/proc/{p}/cmdline").read().split("\0"); e=open(f"/proc/{p}/environ").read().split("\0"); d=os.readlink(f"/proc/{p}/cwd")
        except OSError: continue
        o=[a for a in c if a.startswith("out/")]
        if d==H and o and there(f"in/{o[0][4:]}/ready") and c[0].endswith("python3") and any(a.endswith("/onface.py") for a in c) and not any(a.endswith("share.py") for a in c): q=P.setdefault(o[0][4:],{}); k=helper(q) if any(v.startswith("HELP=") for v in e) else "strip"; q[k]=Old(int(p)); say(o[0][4:],k,"runs already, number",p)
def stretches(n): w=int(open(f"in/{n}/s.txt").read().split()[1]); S=int(E.get("STRETCH","14336")); k=-(-w//S); return k-1 if k>1 and w-(k-1)*S<S//4 else k
def free(n): d,r=note(n); return stretches(n)-len(d|r)   # stretches nobody has begun
def main():
    os.makedirs("out",exist_ok=True); adopt(); say("on watch:",K,"at most",AT,"programs")
    while not there("STOP"):
        for n,q in list(P.items()):   # who has ended
            for k,p in list(q.items()):
                if p.poll() is None: continue
                del q[k]; say(n,k,"ended with",p.returncode)
                if k!="strip":
                    if p.returncode: U[n]=U.get(n,0)+1
                    continue
                if there(f"out/{n}/figures.json"):
                    r=sp.run([PY,K+"/tools/bench/contest/movepass.py",f"in/{n}",f"out/{n}"],env={**E,"UM":scan(n)[1],"PASSNAME":"top-passed" if there(f"in/{n}/crop.json") else "PASSED"},stdout=sp.PIPE,stderr=sp.STDOUT,text=True); say(n,r.stdout.strip()[-600:])
                    if there(f"out/{n}/top-passed"): r=sp.run([PY,K+"/tools/bench/contest/topthird.py","back",f"in/{n}",f"out/{n}",f"{IN}/{n}"],stdout=sp.PIPE,stderr=sp.STDOUT,text=True); say(n,r.stdout.strip()[-600:]); os.rename(f"out/{n}/top-passed",f"out/{n}/"+("HELD" if r.returncode else "PASSED"))
                    if there(f"out/{n}/PASSED"):   # s.txt with the laying's corner, as the kit has it: takemap.py puts 0 0 there
                        k,o=(open(f).read() for f in (f"{IN}/{n}/s.txt",f"out/{n}/s.txt")); k.split()[:2]==o.split()[:2] and (open(f"out/{n}/s.txt.new","w").write(k),os.replace(f"out/{n}/s.txt.new",f"out/{n}/s.txt"))
                        shutil.rmtree(f"out/{n}/work",ignore_errors=True); open("SKIP","a").write(n+"\n")   # (its kit still lies there when out/NAME has been fetched and is gone)
                else:
                    T[n]=T.get(n,0)+1; say(n,"stopped short, time",T[n])
                    if T[n]>2: open(f"out/{n}/FAILED","w").close(); say(n,"FAILED: left for a person to look at")
        skip=set(lines("SKIP")); N=[n for n in os.listdir(IN) if n not in skip and not there(f"{IN}/{n}/NOT-FOR-THE-MOVER") and there(f"{IN}/{n}/sums.txt")] if there(IN) else []; first=lines("ORDER"); N.sort(key=lambda n:(first.index(n) if n in first else len(first),"RESERVED" in n,os.path.getmtime(f"{IN}/{n}/sums.txt")))
        N=[n for n in N if not any(there(f"out/{n}/{e}") for e in ("figures.json","FAILED"))]
        last=lambda n: there(f"in/{n}/ready") and len({f for f in note(n)[0]})>=stretches(n)   # only the last look is left
        busy=sum(k!="strip" for q in P.values() for k in q)+sum(1 for n,q in P.items() if "strip" in q and ("LASTHOLDS" in E or not last(n))); did=False
        for n in N:
            if busy>=AT: break
            q=P.setdefault(n,{})
            if "strip" not in q:
                if not whole(n): continue
                h,w=map(int,open(f"{IN}/{n}/s.txt").read().split()[:2]); need=max(45e9,120*h*w if there(f"out/{n}/work/scan/c") else 150*h*w)   # 150 bytes a node: two copies, the stretches in work, the scan's pieces round them; where ahead.py has brought the scan already, 120
                if shutil.disk_usage(H).free<need:
                    if not U.get((n,"disk")): U[n,"disk"]=1; say(n,f"waits: under {need/1e9:.0f} GB of disk free")
                    continue
                U[n,"disk"]=0
                try: ready(n)
                except Exception as e: T[n]=9; os.makedirs(f"out/{n}",exist_ok=True); open(f"out/{n}/FAILED","w").close(); say(n,"kit cannot be read:",repr(e)[:300]); continue
                q["strip"]=start(n); busy+=1; did=True; say(n,"starts,",stretches(n),"stretches")
            while busy<AT and "strip" in q and len(q)<EACH and U.get(n,0)<3 and free(n)>max(1,len(q)-len(note(n)[1]-note(n)[0])): k=helper(q); q[k]=start(n,k); busy+=1; did=True; say(n,"gets one more program,",len(q),"now")   # (as long as more stretches wait than programs that have none yet)
        time.sleep(3 if did else 10)
    say("off watch; what runs goes on")
if __name__=="__main__": main()
