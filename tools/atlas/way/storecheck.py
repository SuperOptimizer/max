"""storecheck.py OUT JOB=FOLDER[@N] .. (or JOB=STRIP[@N]): finished results of rented jobs in the private store compared with their public copies by a verified rented machine (storechk.py there; links over ssh's stdin only). OUT: a line PATH sha256 bytes for every result whose maps and volumes are all public with the same sha256; what is not goes to OUT.left with the reason. @N: only the first N lines of done.tsv"""
import sys,os,json,subprocess,time,glob
H=os.path.expanduser("~").replace(chr(92),"/"); os.chdir(H+"/inkgen/atlas"); sys.path[:0]=["strips",H+"/max-wt/spot/tools/rent"]; import far,spot
O=sys.argv[1]; F={}; L=[]; I={}
for a in sys.argv[2:]:
    j,f=a.split("="); f,_,n=f.partition("@")
    if not os.path.exists(f"{H}/win/spot/jobs/{j}/done.tsv"): continue   # (nothing done yet)
    if "/" not in f: J=json.load(open(f"strips/{f}/spec.json")); f=f"{J['scroll']}/representations/predictions/ink/reader-v3-v4-studio-"+J["url"].split("/")[-1]   # (a strip's name does as well)
    F[j]=f; R=[l.rstrip("\n").split("\t") for l in open(f"{H}/win/spot/jobs/{j}/done.tsv")]; P=[set(open(os.path.dirname(q)+"/sent.txt").read().split()) for q in glob.glob("strips/*/AUTO") if open(q).read().strip()==j and os.path.exists(os.path.dirname(q)+"/sent.txt")]; R=[c for c in R if c[1] in P[0]] if P else R   # (only what autoup.py has sent: the rest would be fetched for nothing)
    L+=[dict(path=f"{j}/out/{c[1]}.tar.zst",sha256=c[5],size=int(c[4])) for c in R[:int(n) if n else None]]
have=set(l.split("\t")[0] for l in open(O)) if os.path.exists(O) else set(); L=[l for l in L if l["path"] not in have]; ST=getattr(spot,"ST",None) or spot.Store(); say=lambda *a:print(time.strftime("%H:%M:%S",time.gmtime()),*a,flush=True); say(len(L),"results, %.1f GB"%(sum(l["size"] for l in L)/1e9))
m=[x for x in far.machines() if x[0].startswith(os.environ.get("ON","max-spot-lay2"))][0]; R="/root/a80a/chk"; r=subprocess.run(far.ssh(m)+[f"mkdir -p {R} && cat > {R}/storechk.py"],input=open("strips/storechk.py","rb").read(),capture_output=True); assert r.returncode==0
no=[]
while L:
    A,L=L[:60],L[60:]
    U=ST.links([(l["path"],l["sha256"],l["size"]) for l in A]); B=[dict(l,url=u) for l,u in zip(A,U) if u]   # (one question for all: asked one by one, 60 links once hung for ten minutes)
    r=subprocess.run(far.ssh(m)+[f"cd {R} && exec nice -n 19 /root/a80a/v/bin/python -u storechk.py -n "+os.environ.get("CONN","4")],input=json.dumps(dict(folders=F,links=B)),capture_output=True,text=True); S={b["path"]:b for b in B}; k=n=0
    for l in r.stdout.split("\n"):
        if not l.startswith("{"): continue
        q=json.loads(l); b=S[q["path"]]; n+=1
        if q["ok"]: k+=1; open(O,"a",newline="\n").write(f"{q['path']}\t{b['sha256']}\t{b['size']}\n")
        else: open(O+".left","a",newline="\n").write(json.dumps(q)+"\n")
    say(k,"the same of",n,"checked;",len(L),"left"); assert n==len(B),"not all came back"; no+=[l for l in A if l["path"] not in S]
say("DONE;",len(no),"without a link, not checked: run it once more" if no else "")
