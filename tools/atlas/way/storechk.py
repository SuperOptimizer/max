"""storechk.py [-n 6] < JSON: on a rented machine: is every map and volume inside finished results of the private store the same as its public copy? {"folders": {JOB: FOLDER on ash2txt}, "links": [{path, sha256, size, url}]}: an archive's own hash is checked, then each member's sha256 against the file fetched back from FOLDER/maps or /volumes (a heldout top by its public name). A line of JSON a result; no login, and no link in any word it says"""
import sys,json,io,os,re,hashlib,tarfile,time,urllib.request,urllib.parse,zstandard,multiprocessing as mp
WEB="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
class Hashed(io.RawIOBase):
    def __init__(s,u): s.r,s.h=urllib.request.urlopen(u,timeout=60),hashlib.sha256()
    def readable(s): return True
    def readinto(s,b): d=s.r.read(len(b)); s.h.update(d); b[:len(d)]=d; return len(d)
def far(p):
    for t in range(5):
        try:
            h=hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(WEB+urllib.parse.quote(p),headers={"User-Agent":"python"}),timeout=60) as r:
                while d:=r.read(1<<20): h.update(d)
            return h.hexdigest()
        except urllib.error.HTTPError as e:
            if e.code==404: return "not there"
        except Exception: pass
        time.sleep(3*2**t)
    return "not fetched"
def one(a):
    l,F=a; p=os.path.basename(l["path"])[:-8]; r=dict(path=l["path"],ok=False,files=0,other=[],bad=[])
    try:
        for t in range(3):
            H={}; s=Hashed(l["url"])
            try:
                with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(s),mode="r|") as T:
                    for m in T:
                        if not m.isfile(): continue
                        h=hashlib.sha256(); g=T.extractfile(m)
                        while d:=g.read(1<<20): h.update(d)
                        H[os.path.basename(m.name)]=h.hexdigest()
                while s.readinto(bytearray(1<<16)): pass
                break
            except (OSError,EOFError,tarfile.TarError):
                if t==2: raise
                time.sleep(5)
        if s.h.hexdigest()!=l["sha256"]: raise ValueError("the archive has another hash")
        for n,h in H.items():
            if n.endswith(".parquet"): q=["maps/"+n]
            elif n.endswith(".HELDOUT-TOP.tar"): q=["volumes/HELDOUT-TOP/HELDOUT-TOP-"+n.replace(".HELDOUT-TOP","")]
            elif n.endswith(".tar"): q=["volumes/"+n]
            else: r["other"].append(n); continue
            r["files"]+=1; w=far(F+"/"+q[0]); w==h or r["bad"].append([n,w if w.startswith("not") else "another"])
        r["ok"]=r["files"]>0 and not r["bad"]
    except Exception as e: r["why"]=re.sub(r"https?://\S+","URL",f"{type(e).__name__}: {e}")[:200]
    return r
if __name__=="__main__":
    J=json.load(sys.stdin); L=[(l,J["folders"][l["path"].split("/")[0]]) for l in J["links"]]
    with mp.get_context("fork").Pool(int(sys.argv[sys.argv.index("-n")+1]) if "-n" in sys.argv else 6) as p:
        for r in p.imap_unordered(one,L): print(json.dumps(r),flush=True)
    print("CHECKED",len(L),flush=True)
