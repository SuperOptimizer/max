"""serve.py [PORT]: the scribble page (site/ under $SCRIB, ~/scribble, as it stands) on this machine at http://localhost:PORT (8712), and its lines as files: lines/ID.json beside it, the last 40 savings of each piece in lines/old. It listens on this machine only; other computers of its owner reach it through "tailscale serve --bg --http=80 PORT", under the names that stand in $SCRIB/hosts.txt.
The page asks window.claude.use("db"); a script put in while serving gives it a data base of the same calls over GET lines and PUT lines/ID, so site/ stays one source for every place."""
import http.server,json,os,re,sys,threading,time
R=os.path.abspath(os.environ.get("SCRIB",os.path.expanduser("~/scribble"))); SITE=os.path.join(R,"site"); L=os.path.join(R,"lines"); OLD=os.path.join(L,"old"); PORT=int(sys.argv[1]) if len(sys.argv)>1 else 8712
os.makedirs(OLD,exist_ok=True); LOCK=threading.Lock(); ID=re.compile(r"[A-Za-z0-9._-]{1,80}"); HOSTS={f"localhost:{PORT}",f"127.0.0.1:{PORT}"}; HOSTS|=set(open(os.path.join(R,"hosts.txt")).read().split()) if os.path.exists(os.path.join(R,"hosts.txt")) else set()
TYPES={".html":"text/html; charset=utf-8",".js":"text/javascript; charset=utf-8",".webp":"image/webp",".png":"image/png",".jpg":"image/jpeg",".json":"application/json",".css":"text/css"}
SHIM=b"""<script>
window.claude={use:async n=>{if(n!=="db")return null;
  const get=async()=>{const r=await fetch("/lines",{cache:"no-store"});if(!r.ok)throw Error("the lines did not load ("+r.status+")");return r.json()};
  return{collection:()=>({onSnapshot(f,bad){get().then(a=>f({metadata:{fromCache:false},docs:a.map(d=>({id:d.id,exists:true,data:()=>d}))}),bad||(()=>{}));return()=>{}}}),
    doc:p=>({async set(d){const r=await fetch("/lines/"+encodeURIComponent(p.split("/").pop()),{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify(d)}).catch(()=>{throw Error("the laptop does not answer")});if(!r.ok)throw Error("the laptop answered "+r.status)}})}}};
</script>
"""
class H(http.server.BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def log_message(self,*a): pass
    def out(self,code,b=b"",t="text/plain; charset=utf-8"):
        self.send_response(code); self.send_header("Content-Type",t); self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-cache"); self.send_header("X-Content-Type-Options","nosniff"); self.end_headers()
        if self.command!="HEAD": self.wfile.write(b)
    def ours(self):   # another web page in the same browser may not read or write here
        return self.headers.get("Host") in HOSTS and self.headers.get("Origin","http://"+self.headers.get("Host","")) in {"http://"+h for h in HOSTS}
    def do_GET(self):
        if not self.ours(): return self.out(403)
        p=self.path.split("?")[0]
        if p=="/lines":
            with LOCK: a=[json.load(open(os.path.join(L,f),encoding="utf8")) for f in sorted(os.listdir(L)) if f.endswith(".json")]
            return self.out(200,json.dumps(a).encode(),TYPES[".json"])
        f=os.path.normpath(os.path.join(SITE,"index.html" if p=="/" else p.lstrip("/"))); e=os.path.splitext(f)[1]
        if not f.startswith(SITE+os.sep) or e not in TYPES or not os.path.isfile(f): return self.out(404,b"not here")
        b=open(f,"rb").read()
        if os.path.basename(f)=="index.html": assert b.count(b"</title>")==1; b=b.replace(b"</title>",b"</title>\n"+SHIM)
        self.out(200,b,TYPES[e])
    do_HEAD=do_GET
    def do_PUT(self):
        n=int(self.headers.get("Content-Length") or 0); i=self.path[len("/lines/"):] if self.path.startswith("/lines/") else ""
        if not self.ours() or not ID.fullmatch(i) or i.startswith(".") or not 0<n<20_000_000: self.close_connection=True; return self.out(403)
        b=self.rfile.read(n)
        try: d=json.loads(b); assert isinstance(d,dict) and d.get("id")==i and d.get("lines")
        except Exception: return self.out(400,b"no document of a piece")
        f=os.path.join(L,i+".json")
        with LOCK:
            if os.path.exists(f):
                os.replace(f,os.path.join(OLD,f"{i}.{int(time.time()*1000)}.json"))
                for q in sorted(x for x in os.listdir(OLD) if x.startswith(i+"."))[:-40]: os.remove(os.path.join(OLD,q))
            with open(f+".new","wb") as o: o.write(b); o.flush(); os.fsync(o.fileno())
            os.replace(f+".new",f)
        self.out(200,b"saved")
if __name__=="__main__":
    print(f"http://localhost:{PORT}",flush=True); http.server.ThreadingHTTPServer(("127.0.0.1",PORT),H).serve_forever()
