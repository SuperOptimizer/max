"""get.py OUT SCROLL VOLUME LEVEL [z0,y0,x0,z1,y1,x1]: whole shards of a scan of the community uploads (VOLUME without .zarr) into OUT/LEVEL, in ranges of 4 MB, 24 at once (the server gives a connection .6 MB/s); goes on where it stopped"""
import json, os, sys, time, itertools, urllib.request, urllib.error, http.client
from concurrent.futures import ThreadPoolExecutor
O, S, V, L = sys.argv[1:5]; B = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{S}/volumes/{V}.zarr/{L}"
def req(q, h={}, m="GET"):
    for i in range(9):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{B}/{q}", headers={"User-Agent": "zarr-fetch", **h}, method=m), timeout=60) as r:
                n = int(r.headers["Content-Length"]); b = r.read() if m == "GET" else n
                if m == "GET" and len(b) != n: raise OSError("short")
                return b
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except (OSError, http.client.HTTPException): pass
        time.sleep(2 ** min(i, 5))
    raise SystemExit("cannot fetch " + q)
D = f"{O}/{L}"; os.makedirs(D, exist_ok=True); j = req("zarr.json"); open(D + "/zarr.json", "wb").write(j); j = json.loads(j); s = j["shape"]; c = j["chunk_grid"]["configuration"]["chunk_shape"]; b = [int(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0, 0, 0, *s]
K = [k for k in itertools.product(*[range(b[i] // c[i], -(-min(b[3 + i], s[i]) // c[i])) for i in range(3)]) if not os.path.exists(f"{D}/c/%d/%d/%d" % k)]; t = time.time(); tot = n0 = 0
with ThreadPoolExecutor(24) as p:
    J = []
    for k, n in zip(K, p.map(lambda k: req("c/%d/%d/%d" % k, m="HEAD"), K)):
        if n is None: continue
        f = f"{D}/c/%d/%d/%d" % k; os.makedirs(os.path.dirname(f), exist_ok=True); tot += n; n0 += 1
        with open(f + ".p", "wb") as h: h.truncate(n)
        def part(q=k, f=f, o=0, e=0):
            d = req("c/%d/%d/%d" % q, {"Range": f"bytes={o}-{e}"})
            with open(f + ".p", "r+b") as h: h.seek(o); h.write(d)
        J.append((f, [p.submit(part, k, f, o, min(o + (1 << 22), n) - 1) for o in range(0, n, 1 << 22)]))
    for f, js in J:
        for x in js: x.result()
        os.replace(f + ".p", f)
print(V, L, s, c, n0, "of", len(K), f"shards, {tot / 1e6:.0f} MB, {time.time() - t:.0f} s", flush=True)
