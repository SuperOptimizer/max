"""diskcheck.py sum DIR... > LIST    md5 of every file under the DIRs, read from the disk (its pages dropped from the cache first): "MD5  PATH"
diskcheck.py s3 DIR/LEVEL URL        a level fetched from the organisers' S3 store against the store's own list: size and ETag (the md5 of an object sent whole; others by size only)
diskcheck.py again DIR URL N         N files of a volume, drawn at random, fetched again and compared
A rented machine with bad memory (2026-12-25): which files on its disk are whole?"""
import hashlib, os, random, sys, time, urllib.request, urllib.parse, xml.etree.ElementTree as X
from concurrent.futures import ThreadPoolExecutor
def md5(p):
    d = os.open(p, os.O_RDONLY); os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED); h = hashlib.md5()
    while b := os.read(d, 1 << 22): h.update(b)
    os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED); os.close(d); return h.hexdigest()
def files(d): return sorted(os.path.join(r, f) for r, _, F in os.walk(d) for f in F)
def get(u):
    for k in range(8):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "zarr-fetch"}), timeout=60).read()
        except OSError as e:
            if getattr(e, "code", 0) == 404: return None
            time.sleep(2 ** k)
    raise SystemExit("gave up on " + u)
c, a = sys.argv[1], sys.argv[2:]; ex = ThreadPoolExecutor(4 if c != "again" else 6)
if c == "sum":
    F = [f for d in a for f in files(d)]
    for f, h in zip(F, ex.map(md5, F)): print(f"{h}  {f}")
elif c == "s3":
    d, u = a[0].rstrip("/"), a[1].rstrip("/") + "/"; host, pre = u.split(".com/", 1); host += ".com/"; E, tok, ns = {}, None, "{http://s3.amazonaws.com/doc/2006-03-01/}"
    while True:
        r = X.fromstring(get(host + "?list-type=2&prefix=" + urllib.parse.quote(pre) + ("&continuation-token=" + urllib.parse.quote(tok, safe="") if tok else "")))
        for o in r.iter(ns + "Contents"): E[o.find(ns + "Key").text[len(pre):]] = (int(o.find(ns + "Size").text), o.find(ns + "ETag").text.strip('"'))
        tok = r.findtext(ns + "NextContinuationToken")
        if not tok: break
    F = [f[len(d) + 1:] for f in files(d) if not f.endswith("absent.txt")]; miss = [k for k in E if k not in set(F)]; size = [f for f in F if f not in E or os.path.getsize(f"{d}/{f}") != E[f][0]]; W = [f for f in F if f in E and "-" not in E[f][1]]
    bad = [f for f, h in zip(W, ex.map(lambda f: md5(f"{d}/{f}"), W)) if h != E[f][1]]; print(f"{d}: {len(F)} files here, {len(E)} in the store, {len(miss)} of them not here, {len(size)} of another size, {len(W)} compared by md5, {len(bad)} differ", bad[:20], size[:5])
elif c == "again":
    d, u, n = a[0].rstrip("/"), a[1].rstrip("/") + "/", int(a[2]); F = [f[len(d) + 1:] for f in files(d) if "/c/" in f]; F = random.Random(int(time.time())).sample(F, min(n, len(F)))
    def one(f):
        b = get(u + f); return b is not None and hashlib.md5(b).hexdigest() == md5(f"{d}/{f}")
    R = list(ex.map(one, F)); print(f"{d}: {len(F)} files fetched again, {R.count(False)} differ", [f for f, r in zip(F, R) if not r])
