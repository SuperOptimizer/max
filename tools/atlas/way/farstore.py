"""farstore.py ID MACHINE: farget.py on that machine for the strip's job (strips/ID/AUTO): its maps from the store and not from ash2txt. far.py calls fill()"""
import sys,os,json,subprocess
H=os.path.expanduser("~").replace(chr(92),"/")
def fill(i,m,R,ssh,say):
    sys.path.insert(0,H+"/max-wt/spot/tools/rent"); import spot; from concurrent.futures import ThreadPoolExecutor as E
    job=open(f"strips/{i}/AUTO").read().strip(); W=open(f"strips/{i}/maps.txt").read().split(); B={n.rsplit("-",1)[0] for n in W}; ST=getattr(spot,"ST",None) or spot.Store()
    L=[(p,f) for p,f in ST.tree(job+"/out").items() if p.endswith(".tar.zst") and os.path.basename(p)[:-8].split("-",1)[1] in B]; say(len(L),"of",len(B),"boxes lie in the store")
    if not L: return
    with E(8) as e: U=list(e.map(lambda q:dict(url=ST.link(q[0]),sha256=q[1][0],box=os.path.basename(q[0])[:-8].split("-",1)[1]),L))
    c=f"cd {R}/inkgen/atlas && nice -n 19 /root/a80a/v/bin/python -u strips/farget.py strips/{i}/maps"
    r=subprocess.run(ssh(m)+[c],input=json.dumps(dict(maps=W,links=U)),capture_output=True,text=True); say((r.stdout.strip() or "farget: no word").split("\n")[-1][:200])
if __name__=="__main__":
    import time; os.chdir(H+"/inkgen/atlas"); sys.path.insert(0,"strips"); import far; i,n=sys.argv[1:3]; m=next(m for m in far.machines() if m[0]==n); R=f"/root/a80a/far/{i}"
    subprocess.run(far.ssh(m)+[f"cat > {R}/inkgen/atlas/strips/farget.py"],input=open("strips/farget.py","rb").read().replace(b"\r",b""),check=True,capture_output=True); fill(i,m,R,far.ssh,lambda *a:print(time.strftime("%H:%M",time.gmtime()),*a,flush=True))
