"""pubsame.py ID..: are the maps of a strip on ash2txt the ones here? every file's size by HEAD, 1 in 15 read whole and compared; deletes nothing"""
import sys,os,http.client,hashlib,random,urllib.parse
from concurrent.futures import ThreadPoolExecutor
def one(a):
    u,f,whole=a; p=urllib.parse.urlparse(u+os.path.basename(f))
    for t in range(4):
        try:
            c=http.client.HTTPSConnection(p.netloc,timeout=90); c.request("GET" if whole else "HEAD",p.path); r=c.getresponse(); b=r.read(); n=int(r.headers["Content-Length"]) if r.status==200 else -r.status; c.close()
            return f,n==os.path.getsize(f) and (not whole or b==open(f,"rb").read()),whole
        except Exception as e: x=repr(e)
    return f,x,whole
for i in sys.argv[1:]:
    u=open(f"strips/{i}/url.txt").read().strip().rstrip("/").replace("/segments/","/representations/predictions/ink/reader-v3-v4-studio-")+"/maps/"; F=[f"strips/{i}/maps/{f}" for f in sorted(os.listdir(f"strips/{i}/maps")) if f.endswith(".parquet")]; W=set(random.Random(1).sample(F,len(F)//15))
    with ThreadPoolExecutor(6) as e: R=list(e.map(one,[(u,f,f in W) for f in F]))
    B=[r for r in R if r[1] is not True]; print(i,len(F),"files, the same",len(F)-len(B),"of them read whole",len(W),"bad",B[:4],flush=True)
    open(f"strips/{i}/pubsame.txt","w").write("".join(f"{f}\t{o}\t{int(w)}\n" for f,o,w in R))
