"""rr.py: a seekable file over HTTPS range requests"""
import io, random, urllib.request, time
H={"User-Agent":"python-urllib"}
class R(io.RawIOBase):
    got=0
    def __init__(s,u): s.u=u; s.p=0; r=urllib.request.urlopen(urllib.request.Request(u,headers=H,method="HEAD"),timeout=60); s.n=int(r.headers["Content-Length"])
    def size(s): return s.n
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def readinto(s,b):
        n=min(len(b),s.n-s.p)
        if n<=0: return 0
        for t in range(12):
            try: d=urllib.request.urlopen(urllib.request.Request(s.u,headers={**H,"Range":f"bytes={s.p}-{s.p+n-1}"}),timeout=60).read(); break
            except Exception:
                if t==11: raise
                time.sleep(min(60,2**t)+random.random()*3)   # (429: too many requests)
        b[:len(d)]=d; s.p+=len(d); R.got+=len(d); return len(d)
