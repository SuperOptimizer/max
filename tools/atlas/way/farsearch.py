"""farsearch.py ID [JOBS]: search1.py (even rows, letter-like shapes) alone, on the machine that draws: for a strip that is public and drawn already (reserved ones are not searched by far.py), before anybody writes that it shows no rows. The maps stay there in look/ID/maps, for close-ups; strips/ID/search-rows.tsv and search-shapes.tsv come home."""
import sys,os,subprocess,json,time; sys.path[:0]=["strips"]; import far; i=sys.argv[1]; n=sys.argv[2] if len(sys.argv)>2 else "10"
say=lambda *a:print(time.strftime("%H:%M",time.gmtime()),*a,flush=True); m=[x for x in far.machines() if x[0].startswith(open("strips/DRAW-ON").read().strip())][0]; R=f"/root/a80a/look/{i}"; b,J=far.pack(i); far.put(m,R,b); W=f"strips/{i}/maps.txt"
subprocess.run(far.ssh(m)+[f"cat > {R}/inkgen/atlas/strips/farget.py"],input=open("strips/farget.py","rb").read().replace(b"\r",b""),capture_output=True)
try: import farstore; farstore.fill(i,m,R,far.ssh,say)
except Exception as e: say("not from the store:",type(e).__name__,str(e)[:200])
sys.path.insert(0,far.T+"way"); import way; S=way.spec(i)
G="""import sys,os,urllib.request; from concurrent.futures import ThreadPoolExecutor as E
u=sys.argv[1]; d=f"strips/{sys.argv[2]}/maps/"; os.makedirs(d,exist_ok=True); L=[n for n in open(f"strips/{sys.argv[2]}/maps.txt").read().split() if not os.path.exists(d+n)]
def one(n):
    for t in range(6):
        try: b=urllib.request.urlopen(urllib.request.Request(u+n,headers={"User-Agent":"python"}),timeout=120).read()
        except OSError: continue
        if b[-4:]==b"PAR1": open(d+n+".t","wb").write(b); os.replace(d+n+".t",d+n); return 1
    return 0
with E(2) as e: print("FROM ASH2TXT",sum(e.map(one,L)),"of",len(L))
"""
env=f"cd {R}/inkgen/atlas && HOME={R} OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 19 /root/a80a/v/bin/python -u "
r=subprocess.run(far.ssh(m)+[f"cat > {R}/inkgen/atlas/g.py; "+env+f"g.py {far.TOP}{S['maps']}/maps/ {i}"],input=G.encode(),capture_output=True); say(r.stdout.decode().strip()[-300:],r.stderr.decode()[-300:] if r.returncode else "")
if n=="0": subprocess.run(far.ssh(m)+[f"ln -sfn {R}/inkgen/atlas/strips/{i}/maps /root/a80a/look/{i}/maps"],stdin=subprocess.DEVNULL); say("MAPS THERE",i); sys.exit()
r=subprocess.run(far.ssh(m)+[env+f"strips/search1.py {i} {n}"],stdin=subprocess.DEVNULL,capture_output=True,text=True); say((r.stdout or r.stderr).strip()[-1800:])
for f in ("search-rows.tsv","search-shapes.tsv"):
    g=subprocess.run(far.ssh(m)+[f"cat {R}/inkgen/atlas/strips/{i}/{f}"],stdin=subprocess.DEVNULL,capture_output=True); r.returncode==0 and g.returncode==0 and open(f"strips/{i}/{f}","wb").write(g.stdout)
subprocess.run(far.ssh(m)+[f"ln -sfn {R}/inkgen/atlas/strips/{i}/maps /root/a80a/look/{i}/maps"],stdin=subprocess.DEVNULL); say("SEARCHED",i)
