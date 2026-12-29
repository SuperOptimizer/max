"""fetch.py OUT NAME:LEVEL[:z0,y0,x0,z1,y1,x1]...: whole shards of the fragments' scans, as stored, resumable; 404 = all zero, listed in absent.txt"""
import json, os, sys, time, urllib.request, urllib.error, itertools
from concurrent.futures import ThreadPoolExecutor
B = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
V = {"cass94snumero": "20261205154307", "PHerc1756p": "20261205132653", "PHerc1585p": "20261205015902", "PHerc0525": "20261202220017", "PHerc1482p": "20261201174606", "PHerc1592p": "20261204170816", "PHerc0608p": "20261205092544"}
def get(u, o):
    if os.path.exists(o): return 0
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "zarr-fetch"}), timeout=60) as r, open(o + ".p", "wb") as f:
                n = int(r.headers["Content-Length"])
                while c := r.read(1 << 20): f.write(c)
            if os.path.getsize(o + ".p") != n: raise OSError("short")
            os.replace(o + ".p", o); return n
        except urllib.error.HTTPError as e:
            if e.code == 404: return -1
        except OSError: pass
        time.sleep(2 ** min(t, 5))
    raise SystemExit("gave up on " + u)
def main(out, jobs, nthr=6):
    for j in jobs:
        p = j.split(":"); u = f"{B}{p[0]}/volumes/{V[p[0]]}-8.139um-1.65m-99keV-masked.zarr/{p[1]}"; d = f"{out}/{p[0]}/{p[1]}"; os.makedirs(d, exist_ok=True)
        get(u + "/zarr.json", d + "/zarr.json"); s = json.load(open(d + "/zarr.json"))["shape"]; b = list(map(int, p[2].split(","))) if len(p) > 2 else [0, 0, 0, *s]
        gone = set(open(d + "/absent.txt").read().split()) if os.path.exists(d + "/absent.txt") else set()
        def one(k):
            q = "%d/%d/%d" % k
            if q in gone: return 0
            os.makedirs(f"{d}/c/{k[0]}/{k[1]}", exist_ok=True); n = get(f"{u}/c/{q}", f"{d}/c/{q}")
            if n < 0: open(d + "/absent.txt", "a").write(q + "\n")
            return max(n, 0)
        t = time.time(); K = list(itertools.product(*[range(b[i] // 1024, (min(b[3 + i], s[i]) + 1023) // 1024) for i in range(3)]))
        with ThreadPoolExecutor(nthr) as ex: n = sum(ex.map(one, K))
        print(j, s, f"{n / 1e6:.1f} MB of {len(K)} shards in {time.time() - t:.0f} s", flush=True)
if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
