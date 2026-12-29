"""remote.py N JOB FOLDER HOST PORT [--dry]: the finished boxes of JOB that are not public yet go from the store to ash2txt over a verified machine (storepub.py there in /root/a80a), in batches of 12, new links each time; strips/N/{area.json,volumes.txt,maps.txt} are kept up. Links and the login go over ssh's stdin only"""
import os; HOME=os.path.expanduser("~").replace(chr(92),"/")
import json,os,subprocess,sys
N,JOB,F,H,P=sys.argv[1:6]; B=HOME+"/inkgen/atlas/"; D=B+"strips/"+N+"/"; Y=B+"venv/Scripts/python.exe"
rd=lambda f:set(open(D+f).read().split()) if os.path.exists(D+f) else set()
sys.path.insert(0,HOME+"/max-wt/spot/tools/rent"); import spot; from concurrent.futures import ThreadPoolExecutor
ST=getattr(spot,"ST",None) or spot.Store()
def links():   # the list once a round, signed links only for the boxes that go next (28 December: a link takes seconds on the laptop's line)
    return [dict(path=p,sha256=f[0],size=f[1]) for p,f in ST.tree(JOB+"/out").items() if p.endswith(".tar.zst")]
bad={}
while 1:
    if not os.path.exists(D+"GO"): sys.exit("NOT LOOKED AT "+N+": maps and volumes stay in the private store until strips/"+N+"/GO is there (28 December 2026)")
    if os.path.exists(D+"HOLD"): sys.exit("HELD "+N+": "+open(D+"HOLD").read().strip())   # nothing of this strip goes up until the file is gone
    V=rd("volumes.txt"); L=[l for l in links() if (b:=os.path.basename(l["path"])[:-8].split("-",1)[1]+".tar") not in V and os.path.basename(l["path"])[:-8] not in rd("sent.txt") and bad.get(l["path"],0)<2]
    if os.environ.get("BACK"): L=L[::-1]   # (a second run beside the first begins at the other end)
    print(len(L),"boxes to go, %.1f GB"%(sum(l["size"] for l in L)/1e9),flush=True)
    if not L or "--dry" in sys.argv: break
    with ThreadPoolExecutor(8) as ex: [l.__setitem__("url",u) for l,u in zip(L[:12],ex.map(lambda l:ST.link(l["path"]),L[:12]))]
    q=subprocess.Popen(["ssh","-p",P,"-i",os.path.expanduser("~/.ssh/id_ed25519"),"-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","HostKeyAlias="+os.environ["ALIAS"],"-o","UserKnownHostsFile="+HOME+"/win/spot/known-"+os.environ["ALIAS"],"-o","ServerAliveInterval=20","root@"+H,"cd /root/a80a && exec nice v/bin/python -u storepub.py "+os.environ.get("TD","t")+" -n "+os.environ.get("N","4")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True); q.stdin.write(json.dumps({"folder":F,"held":bool(json.load(open(D+"spec.json")).get("top")),"links":L[:12]})+"\n"); q.stdin.write(open(os.path.expanduser("~/ash2txt")).read()); q.stdin.close(); seen=set()
    for l in q.stdout:
        if not l.startswith("{"): print(l.strip()[:200],flush=True); continue
        r=json.loads(l); seen.add(r["piece"])
        if not r["ok"]: print("FAULT",r["piece"],r.get("why"),flush=True); [bad.__setitem__(x["path"],bad.get(x["path"],0)+1) for x in L if os.path.basename(x["path"])[:-8]==r["piece"]]; continue
        A=json.load(open(D+"area.json")) if os.path.exists(D+"area.json") else {}; A.update({k:[n,s*(9.362e-4)**2] for k,(n,s) in r["maps"].items()}); json.dump(A,open(D+"area.json","w")); open(D+"maps.txt","a",newline="\n").write("".join(k+"\n" for k in r["maps"] if k not in rd("maps.txt")))
        if r["volume"]: open(D+"volumes.txt","a",newline="\n").write(r["volume"]+"\n")
        open(D+"sent.txt","a",newline="\n").write(r["piece"]+"\n")   # (a reserved part has no volume)
        print(r["piece"],len(r["maps"]),"maps %.2f GB"%(r["bytes"]/1e9),flush=True)
    q.wait()
    for l in L[:12]:
        if os.path.basename(l["path"])[:-8] not in seen: bad[l["path"]]=bad.get(l["path"],0)+1
print("REMOTE DONE",N,len(rd("volumes.txt")),"volumes public; faults:",sorted(k for k,v in bad.items() if v))
