"""farplan.py ID STOP [--test]: way.py's first step (the map fetched and laid open, the plan, the box files) on a verified rented machine, so that neither the map (1 GB) nor the box files (.8 GB, half an hour of upload) go over the laptop's line; at home only the air threshold is measured, on 30 small pieces. 28 December 2026.
way.py in ID STOP calls it while strips/FARPLAN is there. It ends as way.py does: "LISTED NAME.txt" and win/spot/in/NAME.txt. strips/ID/AT names the machine where the map lies open already (early.py: a strip whose folder is not public yet). --test: nothing is sent up or listed; the results stay in strips/ID/fartest
With listed, a function: once the box files are made the list is written and listed() called, and they go up meanwhile over conn connections: a card needs longer to begin than the upload takes, and asks again for a file that is not there yet. air_only: ends with the air threshold in strips/ID/spec.json (from a map that is not the last one: 30 December 2026)"""
import sys,os,json,io,re,time,glob,shutil,tarfile,hashlib,subprocess,urllib.request,zstandard
H=os.path.expanduser("~").replace(chr(92),"/"); T=H+"/max-wt/atlas/tools/atlas/"; TOP="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; say=lambda *a:print(time.strftime("%H:%M",time.gmtime()),*a,flush=True)
def main(i,stop,test=False,air_only=False,conn=3,listed=None):
    os.chdir(H+"/inkgen/atlas"); sys.path[:0]=["strips",T+"way"]; import far,way; J=way.spec(i); D=f"strips/{i}/"; pr=H+"/ink/private/heldout-ink.tsv"; assert J["scroll"]!="PHerc1218","by hand"
    at=D+"AT"; m=[x for x in far.machines() if x[0]==open(at).read().strip()][0] if os.path.exists(at) else far.ready(25); R=f"/root/a80a/plan/{i}"; HH=R+"/home-a80a"; A="inkgen/atlas/"; X="max-wt/atlas/tools/atlas/"; name=os.path.basename(H); b=io.BytesIO(); C=f"{TOP}{J['maps']}"
    with zstandard.ZstdCompressor(level=9).stream_writer(b,closefd=False) as z, tarfile.open(fileobj=z,mode="w|") as t:
        def add(n,d,mode=0o644): q=tarfile.TarInfo(n); q.size=len(d); q.mode=mode; t.addfile(q,io.BytesIO(d))
        for f in ("way/way.py","way/words.py","way/hand.py","way/slab.py","way/again.py","way/gaps.py","strip.py","patch.py","boxes.py","unmap.py","pub.py"): s=open(T+f,encoding="utf8").read(); assert name not in s,f; add(X+f,s.encode())
        for f in ("win.py","pics.py","pdone.py","extra.json","lower.tpl","reserved.tpl","segL.tpl","segR.tpl"): s=open("strips/"+f,encoding="utf8").read(); assert name not in s,f; add(A+"strips/"+f,s.encode())
        [add("max-wt/atlas/data/"+f,open(H+"/max-wt/atlas/data/"+f,"rb").read()) for f in ("heldout-ink.tsv","drawn-judge.tsv")]; add("ink/tch/arm/slab-taught.tsv",open(H+"/ink/tch/arm/slab-taught.tsv","rb").read()); add("win/spot/in/.keep",b"")
        if os.path.exists(pr) and (P:=[l for l in open(pr,encoding="utf8").read().split("\n") if J["scroll"] in l.split("\t")[1:2]]): add("ink/private/heldout-ink.tsv",("\n".join(P)+"\n").encode())   # (this scroll's lines only)
        for f in ("url.txt","TEAM.txt","SEEN.txt","WAIT","need.npz","side/never-train.tsv","side/flat-slips.tsv"): os.path.exists(D+f) and add(A+D+f,open(D+f,"rb").read())
        S={k:v for k,v in J.items() if k not in ("R","unwrap","name","maps","seg","nolabels") and not (test and k in ("air","cm2","price","holdbox","holdmm","slips","top"))}; (test or os.path.exists("strips/GAPS")) and S.setdefault("gaps",True); add(A+D+"spec.json",json.dumps(S).encode())
    far.put(m,HH,b.getvalue()); env=f"cd {HH}/{A} && HOME={HH} WAYPY=/root/a80a/v/bin/python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={HH}/{X} "
    sh=lambda c,**k: subprocess.run(far.ssh(m)+[c],capture_output=True,**({"stdin":subprocess.DEVNULL} if "input" not in k and "stdin" not in k else {}),**k)
    def step(n):
        p=subprocess.Popen(far.ssh(m)+[env+f"FAR={n} JOBS={jobs} nice -n 19 /root/a80a/v/bin/python -u {HH}/{X}way/way.py in {i} {stop}"],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace"); o=[]
        for l in p.stdout:
            if "vast.ai" in l or l.startswith("Have fun"): continue
            o.append(l); print(l.rstrip()[:600],flush=True)
        assert p.wait()==0,f"step {n} failed on {m[0]}"; return o
    w=sh("free -g | awk 'NR==2{print $7}'; cut -d' ' -f1 /proc/loadavg; nproc").stdout.decode().split(); w=[float(v) for v in w[-3:]]; jobs=int(max(4,min(10,(w[0]-50)//3,w[2]-w[1]))) if w[0]>70 else 6   # (laying comes first: it takes up to 60 GB, and once ran a machine out of memory; all of ours together stay under 40)
    say("planned on",m[0],"; %.0f GB free, load %.0f of %.0f, %d processes"%(*w,jobs)); step(1); q=sh(f"cat {HH}/{A}{D}bits.npz"); assert q.returncode==0; W=D+("fartest/" if test else ""); os.makedirs(W,exist_ok=True); open(W+"bits.npz","wb").write(q.stdout); S=json.loads(sh(f"cat {HH}/{A}{D}spec.json").stdout)
    if not S.get("air"):
        os.environ["AIRSCAN"]=J["scan"]; t=way.run("new/airt.py",W+"bits.npz",30,W+"air"); say(t); S["air"]=int(re.search(r"Otsu (\d+)",t).group(1)); shutil.rmtree(W+"air")
    r=sh(f"cat > {HH}/{A}{D}spec.json",input=json.dumps(S,indent=1).encode()); assert r.returncode==0
    if air_only: json.dump(S,open(D+"spec.json","w"),indent=1); sh(f"rm -r {R}"); return say("PLANNED for the threshold only, air below",S["air"])
    step(2); n=int(sh(f"wc -l < {HH}/{A}new/{i}/pieces.txt").stdout)
    if not test:
        with open(H+"/ash2txt","rb") as k: sent=subprocess.Popen(far.ssh(m)+[env+f"/root/a80a/v/bin/python {HH}/{X}pub.py new/{i}/pub {J['maps']} -n {conn} --readall --grow README.md"],stdin=k,stdout=open(D+"boxes-up.log","wb"),stderr=subprocess.STDOUT)
        def up():
            c=sent.wait(); l=(open(D+"boxes-up.log",encoding="utf8",errors="replace").read().strip().split("\n") or [""])[-1]; say(l[-300:]); assert c==0 and l.startswith("PUBLISHED") and " 0 faults" in l,"not all box files are up"
            k=len(set(re.findall(r'href="([^"]*\.npz)"',way.get(C+"/boxes/").decode()))); assert k==n,f"{k} of {n} boxes up"
        listed or up()
    F=[f"new/{i}/{f}" for f in ("s.txt","s.g.u8","s.jump.u8","strips.tsv","files.tsv","pieces.txt","d/strip.json","d/plan.json","keep/strip.json","keep/plan.json")]+[D+f for f in ("spec.json","hold.json","end.json","slab-ground.npz","pics.json","order.txt","live/README.md","seg/README.md")]
    q=sh(f"cd {HH}/{A} && ls {' '.join(F)} 2>/dev/null > /root/a80a/plan/{i}.list; tar c -T /root/a80a/plan/{i}.list | zstd -T8 -9 2>/dev/null || tar c -T /root/a80a/plan/{i}.list"); assert q.returncode==0 and len(q.stdout)>1000,q.stderr[-300:]
    d=q.stdout; d=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(d)).read() if d[:4]==b"\x28\xb5\x2f\xfd" else d; got=[]
    with tarfile.open(fileobj=io.BytesIO(d)) as t:
        for e in t:
            assert e.isfile() and e.name in F,e.name; o=(W if test else "")+e.name; os.makedirs(os.path.dirname(o),exist_ok=True); open(o,"wb").write(t.extractfile(e).read()); got.append(e.name)
    f=(W if test else "")+f"new/{i}/d/strip.json"; K=json.load(open(f)); K["prefix"]=f"{H}/inkgen/atlas/new/{i}/s"; K.get("blank") and K.update(blank=f"{H}/inkgen/atlas/new/{i}/s.air.u8"); json.dump(K,open(f,"w")); os.makedirs(f"new/{i}/pub/boxes",exist_ok=True); os.makedirs(D+"maps",exist_ok=True)
    say(len(got),"files home, %.1f MB"%(len(q.stdout)/1e6)); listed or sh(f"rm -r {R}")
    if test: return
    wait=os.path.exists(D+"WAIT"); wait or shutil.copy(f"new/{i}/pieces.txt",f"{H}/win/spot/in/{J['name']}.txt"); say("READY, not listed (file WAIT): the side is looked at first;" if wait else "LISTED",J["name"]+".txt",n,"boxes",*([f"for the card: TOP={S['top']}"] if S.get("top") and not (J["R"] or J["nolabels"]) else []))
    if listed: listed(); up(); sh(f"rm -r {R}")
if __name__=="__main__": main(sys.argv[1],float(sys.argv[2]),"--test" in sys.argv)
