"""far.py ID [--draw-only]: the pictures of a strip whose maps are all public, drawn and sent to ash2txt by a verified rented machine; over the laptop's line go only the plan, the unwrap's grades and the small overview for sending (strips/ID/overview-send.jpg). 28 December 2026.
The machine: win/spot/verified.tsv, laying machines first, 12 GB free. The login goes over ssh's stdin into pub.py's memory. strips/ID/far.json says that it is done (autoup.py then sends boxes.csv and the last README)"""
import threading,sys,os,json,io,re,time,glob,tarfile,subprocess,zstandard
H=os.path.expanduser("~").replace(chr(92),"/"); os.chdir(H+"/inkgen/atlas"); T=H+"/max-wt/atlas/tools/atlas/"; TOP="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; NOT=("wind24","dense1","ink7","1218","0211","max-spot-lay4")   # (lay4: only for counting, its line is slow)
def ssh(m): return ["ssh","-p",m[3],"-i",H+"/.ssh/id_ed25519","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","HostKeyAlias="+m[1],"-o",f"UserKnownHostsFile={H}/win/spot/known-{m[1]}","-o","ServerAliveInterval=20","-o","ConnectTimeout=20","root@"+m[2]]
def machines():
    L=[l.rstrip("\n").split("\t") for l in open(H+"/win/spot/verified.tsv") if l.strip()]; no=("max-spot-lay",) if os.path.exists(H+"/win/spot/in/no-upload-over-lay") else ()
    return sorted([l for l in L if len(l)>4 and not any(k in l[0] for k in NOT+no) and float(l[4])-time.time()>3600 and os.path.exists(f"{H}/win/spot/known-{l[1]}")],key=lambda l:("max-spot-lay" not in l[0],-float(l[4])))
def ready(gb,lay=0):   # the first of them that is ready and has the room (lay: more than that on the laying machines, whose disks the laying itself fills: one was full on 29 December 2026)
    say=lambda *a:print(time.strftime("%H:%M",time.gmtime()),*a,flush=True)
    def busy(m):   # load a core: the laying machines work for others too
        try: w=subprocess.run(ssh(m)+["cut -d' ' -f1 /proc/loadavg; nproc; ps ax -o comm | grep -c '^uwk'"],capture_output=True,text=True,timeout=40).stdout.split(); return float(w[-3])/float(w[-2])+5*(float(w[-1])>0)   # (a machine that counts turns comes last: PHerc0172's overview crawled on one, 30 December 2026)
        except Exception: return 9.
    on=open("strips/DRAW-ON").read().strip() if os.path.exists("strips/DRAW-ON") else "-"   # (the machine that whoever keeps them names for this work now)
    for m in sorted(machines(),key=lambda m:(not m[0].startswith(on),"max-spot-lay" not in m[0],busy(m) if "max-spot-lay" in m[0] else 0)):
        if on!="-" and not m[0].startswith(on): continue   # (that one only: the others lay and move)
        r=subprocess.run(["sh","strips/upbox.sh",m[1],m[2],m[3]],capture_output=True,text=True,timeout=900)
        if "READY" not in r.stdout: say("not ready",m[0]); continue
        r=subprocess.run(ssh(m)+["df --output=avail -BG /root | tail -1; nproc; /root/a80a/v/bin/pip -q install pillow scipy 2>&1 | tail -1"],capture_output=True,text=True,timeout=300); w=re.findall(r"\d+",r.stdout)
        if r.returncode==0 and len(w)>1 and int(w[0])>=(max(gb,lay) if "max-spot-lay" in m[0] else gb): return m
        say("no room on",m[0],r.stdout.strip()[:80])
    raise SystemExit("no verified machine with room")
def put(m,R,b):   # a small packed tree into the machine's folder R
    r=subprocess.run(ssh(m)+[f"mkdir -p {R} && cd {R} && /root/a80a/v/bin/python -c 'import sys,tarfile,zstandard; tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(sys.stdin.buffer),mode=\"r|\").extractall(\".\")'"],input=b,capture_output=True); assert r.returncode==0,r.stderr[-400:]
def pack(i):
    J=json.load(open(f"new/{i}/d/strip.json")); J={k:J[k] for k in ("h","w","um","grade","bar","core","scroll","scan","reserved","judge","leave","z_down") if k in J}; b=io.BytesIO(); fonts=re.compile(r'ImageFont\.truetype\("C:/Windows/Fonts/arial(?:bd)?\.ttf",(\d+)\)')
    with zstandard.ZstdCompressor(level=9,threads=4).stream_writer(b,closefd=False) as z, tarfile.open(fileobj=z,mode="w|") as t:
        def add(n,d): q=tarfile.TarInfo(n); q.size=len(d); t.addfile(q,io.BytesIO(d))
        add(f"inkgen/atlas/new/{i}/d/strip.json",json.dumps(J).encode()); add(f"inkgen/atlas/new/{i}/strips.tsv",open(f"new/{i}/strips.tsv","rb").read()); add(f"inkgen/atlas/new/{i}/s.g.u8",open(f"new/{i}/s.g.u8","rb").read()); add(f"inkgen/atlas/strips/{i}/maps.txt",open(f"strips/{i}/maps.txt","rb").read())
        for f in ("win","whole8","grades","ovsend","fardraw","search1","rows","colsD"): s=fonts.sub(r"ImageFont.load_default(\1)",open(f"strips/{f}.py",encoding="utf8").read()).replace(H+"/inkgen/atlas","."); assert not re.search(os.path.basename(H)+"|C:/",s),f; add(f"inkgen/atlas/strips/{f}.py",s.encode())
        for f in ("strippic.py","pub.py","fade.py"): s=open(T+f,encoding="utf8").read(); assert os.path.basename(H) not in s,f; add("max-wt/atlas/tools/atlas/"+f,s.encode())
        if os.path.exists(f"strips/{i}/REGRADE"): add(f"inkgen/atlas/strips/{i}/REGRADE",b"read before the unwrap's last check\n"); add("max-wt/atlas/tools/atlas/regrade.py",open(T+"way/regrade.py","rb").read().replace(b"\r",b""))   # early.py
    return b.getvalue(),J
def main(i,only=False):
    sys.path.insert(0,T+"way"); import way; S=way.spec(i); n=len(open(f"strips/{i}/maps.txt").read().split()); b,J=pack(i); R=f"/root/a80a/far/{i}"; say=lambda *a:print(time.strftime("%H:%M",time.gmtime()),*a,flush=True)
    T0=time.time()
    if os.path.exists("strips/PICS-WAIT"): say(i,"the pictures wait: strips/PICS-WAIT")   # (30 December 2026)
    while os.path.exists("strips/PICS-WAIT"): time.sleep(30)
    MARK=f"strips/{i}/drawn.json"; K=json.load(open(MARK)) if os.path.exists(MARK) else {}; m=next((x for x in machines() if x[0]==K.get("m")),None); o=[]
    if m:   # (30 December 2026: a line that breaks after the drawing costs no second drawing)
        r=subprocess.run(ssh(m)+[f"ls {R}/inkgen/atlas/strips/{i}/up/seg | wc -l"],stdin=subprocess.DEVNULL,capture_output=True,text=True).stdout.split()
        if r[-1:]==[str(K["files"])]: o=K["lines"]; say(i,"is drawn already on",m[0])
    m=m if o else ready(12,30)
    env=f"cd {R}/inkgen/atlas && HOME={R} OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 19 /root/a80a/v/bin/python -u "
    def home():   # the small overview, for sending
        for t in range(4):
            g=subprocess.run(ssh(m)+[f"cat {R}/inkgen/atlas/strips/{i}/overview-send.jpg"],stdin=subprocess.DEVNULL,capture_output=True).stdout
            if g[:2]==b"\xff\xd8" and g[-2:]==b"\xff\xd9": open(f"strips/{i}/overview-send.jpg","wb").write(g); say("overview-send.jpg",len(g)//1000,"kB"); return True
            time.sleep(10*t)
        say("the small overview did not come whole"); return False
    if not o:
        say(i,n,"maps over",m[0],"; %.1f MB sent"%(len(b)/1e6)); put(m,R,b)
        subprocess.run(ssh(m)+[f"cat > {R}/inkgen/atlas/strips/farget.py"],input=open("strips/farget.py","rb").read().replace(b"\r",b""),capture_output=True)
        try: import farstore; farstore.fill(i,m,R,ssh,say)   # the maps come from the store (30 December 2026): ash2txt is asked only for what is missing, over at most strips/DRAW-N connections (8 at most, one drawing machine at a time; 2 when the server is slow)
        except Exception as e: say("not from the store:",type(e).__name__)
        try: g=max(1,min(8,int(open("strips/DRAW-N").read())))
        except (OSError,ValueError): g=2
        try: W=max(2,min(22,int(open("strips/DRAW-JOBS").read())))   # processes
        except (OSError,ValueError): W=8
        def first():   # the overview comes home and goes up while the pictures are still being drawn
            try:
                home()
                for d,f in (("live",S["maps"]),("seg",S["seg"]))[1 if S["R"] else 0:] if not only else ():   # (pub.py wants a file with -RESERVED- in a reserved folder of representations: there it comes with the pictures)
                    with open(H+"/ash2txt","rb") as k: r=subprocess.run(ssh(m)+[env+f"{R}/max-wt/atlas/tools/atlas/pub.py strips/{i}/first/{d} {f} -n 1 --readall"],stdin=k,capture_output=True,text=True)
                    say("OVERVIEW UP:",(r.stdout.strip().split("\n") or [""])[-1][-250:])
            except Exception as e: say("the overview comes with the others:",type(e).__name__)
        ov=None
        p=subprocess.Popen(ssh(m)+[env.replace("OPENBLAS_NUM_THREADS=1",f"OPENBLAS_NUM_THREADS=1 GETS={g}")+f"strips/fardraw.py {i} {TOP}{S['maps']} {W}"],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True); o=[]
        for l in p.stdout:
            o.append(l); say(l.rstrip()[:300])
            if l.split()[1:2]==["OVERVIEW"]: ov=threading.Thread(target=first); ov.start()
        ov and ov.join()
        assert p.wait()==0 and any(" DRAWN " in l for l in o),"not drawn"
        json.dump(dict(m=m[0],files=int(re.findall(r"DRAWN (\d+) pictures"," ".join(o))[0])+2,lines=[l for l in o if re.search(" (DRAWN|FADED|REGRADED:) ",l)]),open(MARK,"w"))
    os.path.exists(f"strips/{i}/overview-send.jpg") and os.path.getmtime(f"strips/{i}/overview-send.jpg")>T0 or home()
    for d,f in (("live",S["maps"]),("seg",S["seg"])) if not only else ():
        with open(H+"/ash2txt","rb") as k: r=subprocess.run(ssh(m)+[env+f"{R}/max-wt/atlas/tools/atlas/pub.py strips/{i}/up/{d} {f} -n 2 --readall"],stdin=k,capture_output=True,text=True)
        l=(r.stdout.strip().split("\n") or [""])[-1]; say(l[-300:]); assert r.returncode==0 and l.startswith("PUBLISHED") and " 0 faults" in l,"not all pictures are up"
    k=[int(x) for x in re.findall(r"DRAWN (\d+) pictures"," ".join(o))][0]; only or json.dump(dict(pictures=k,maps=n,rims=int(([0]+re.findall(r"FADED \d+ pieces, (\d+) of"," ".join(o)))[-1]),regraded=[float(v) for v in re.findall(r"REGRADED: ([\d.]+) cm2 kept, ([\d.]+)"," ".join(o))[-1]] if os.path.exists(f"strips/{i}/REGRADE") else None,machine=m[0],when=time.strftime("%d %H:%M UTC",time.gmtime())),open(f"strips/{i}/far.json","w"))
    if not J.get("reserved"):   # the search for even rows and shapes, a help for the eye (search1.py): a fault in it stops nothing
        r=subprocess.run(ssh(m)+["/root/a80a/v/bin/pip -q install scipy 2>&1 | tail -1; "+env+f"strips/search1.py {i} 12"],stdin=subprocess.DEVNULL,capture_output=True,text=True); say((r.stdout or r.stderr).strip()[-1500:])
        for f in ("search-rows.tsv","search-shapes.tsv"):
            g=subprocess.run(ssh(m)+[f"cat {R}/inkgen/atlas/strips/{i}/{f}"],stdin=subprocess.DEVNULL,capture_output=True); r.returncode==0 and g.returncode==0 and open(f"strips/{i}/{f}","wb").write(g.stdout)
    r=subprocess.run(ssh(m)+[f"rm -r {R}"],stdin=subprocess.DEVNULL,capture_output=True); os.path.exists(MARK) and os.remove(MARK); say("DONE",i,k,"pictures")
if __name__=="__main__": main(sys.argv[1],"--draw-only" in sys.argv)
