"""labhome.py ID JOB TOP [N [WORD]]: finished boxes of JOB with their label volumes to strips/ID/cut/: BOX.tar (taught: ends 3 mm below TOP) and BOX.HELDOUT-TOP.tar; those of an older card package are cut here. Notes in strips/ID/cut.tsv: box, form, bytes, sha256, z range; N: at most so many new ones"""
import sys,os,json,subprocess,hashlib,io,tarfile,urllib.request,zstandard,shutil
i,job,top=sys.argv[1:4]; N=int(sys.argv[4]) if len(sys.argv)>4 else 99; PAT=sys.argv[5] if len(sys.argv)>5 else ""; H=os.path.expanduser("~").replace("\\","/"); os.chdir(H+"/inkgen/atlas"); sys.path.insert(0,H+"/max-wt/atlas/tools/atlas/way"); import cuttop
O=f"strips/{i}/cut"; os.makedirs(O,exist_ok=True); T=f"strips/{i}/cut.tsv"; done=set(l.split("\t")[0] for l in open(T)) if os.path.exists(T) else set(); s=subprocess.run([sys.executable,H+"/max-wt/spot/tools/rent/spot.py","links",job+"/out"],capture_output=True,text=True).stdout; L=json.loads(s[s.index("["):]) if "[" in s else []; k=0
for l in sorted(L,key=lambda l:l["path"]):
    b=os.path.basename(l["path"])[4:-8]
    if b in done or PAT not in b or k>=N or not l["path"].endswith(".tar.zst"): continue
    d=urllib.request.urlopen(l["url"],timeout=120).read(); assert hashlib.sha256(d).hexdigest()==l["sha256"],b; F={}
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(d)),mode="r|") as t:
        for m in t:
            n=os.path.basename(m.name)
            if n in (b+".tar",b+".HELDOUT-TOP.tar"): F[n]=1; open(f"{O}/{n}","wb").write(t.extractfile(m).read())
    k+=1
    if b+".tar" in F and b+".HELDOUT-TOP.tar" not in F and cuttop.reach(f"{O}/{b}.tar")[1]>int(top.split(":")[0]): print("old package:",cuttop.cut(top,3.,O+"/c",f"{O}/{b}.tar")); os.remove(f"{O}/{b}.tar"); [os.replace(a,c) for a,c in ((f"{O}/c/{b}.tar",f"{O}/{b}.tar"),(f"{O}/c/HELDOUT-TOP/HELDOUT-TOP-{b}.tar",f"{O}/{b}.HELDOUT-TOP.tar")) if os.path.exists(a)]
    with open(T,"a",newline="\n") as g:
        for n,f in ((b+".tar","taught"),(b+".HELDOUT-TOP.tar","top")):
            if os.path.exists(f"{O}/{n}"): a,z=cuttop.reach(f"{O}/{n}"); print(n,a,z,flush=True); g.write(f"{b}\t{f}\t{os.path.getsize(O+'/'+n)}\t{hashlib.sha256(open(O+'/'+n,'rb').read()).hexdigest()}\t{a}\t{z}\n")
