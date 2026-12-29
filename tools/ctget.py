"""ctget.py OUT SCROLL/VOLUME.zarr LEVEL z0,y0,x0,z1,y1,x1 [...]: the 1024^3 shards of a volcomp scan (dl.ash2txt.org community-uploads/forrest/volcomp) that
these boxes (voxels of LEVEL) touch, copied as stored into OUT/VOLUME.zarr/LEVEL, and the whole coarsest level 5 beside them. Resumable. A shard that is neither
there nor in absent.txt (the server's 404: all zero) was not fetched. - reads the boxes from stdin, one a line."""
import http.client, json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
S = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
def get(u):
    for t in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "zarr-fetch"}), timeout=120) as r:
                b = r.read()
                if len(b) == int(r.headers["Content-Length"]): return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except (OSError, http.client.HTTPException): pass   # (a body cut short is the second kind)
        time.sleep(2 ** t)
    raise SystemExit("gave up on " + u)
def fetch(out, vol, lv, boxes):
    s, v = vol.split("/"); u, d = f"{S}{s}/volumes/{v}/{lv}", f"{out}/{v}/{lv}"; os.makedirs(d, exist_ok=True)
    if not os.path.exists(d + "/zarr.json"): open(d + "/zarr.json", "wb").write(get(u + "/zarr.json"))
    sh = json.load(open(d + "/zarr.json"))["shape"]; K = set()
    if boxes == "all": boxes = [(0, 0, 0, *sh)]
    for b in boxes:
        r = [range(max(b[i], 0) // 1024, (min(b[i + 3], sh[i]) - 1) // 1024 + 1) for i in range(3)]
        K |= {(z, y, x) for z in r[0] for y in r[1] for x in r[2]}
    gone = set(open(d + "/absent.txt").read().split()) if os.path.exists(d + "/absent.txt") else set()
    T = [k for k in ("c/%d/%d/%d" % k for k in sorted(K)) if k not in gone and not os.path.exists(f"{d}/{k}")]; n = 0
    def one(k):
        b = get(f"{u}/{k}")
        if b is None: open(d + "/absent.txt", "a").write(k + "\n"); return 0
        os.makedirs(os.path.dirname(f"{d}/{k}"), exist_ok=True); open(f"{d}/{k}.part", "wb").write(b); os.replace(f"{d}/{k}.part", f"{d}/{k}"); return len(b)
    with ThreadPoolExecutor(3) as e: n = sum(e.map(one, T))
    print(f"{v}/{lv}: {len(K)} shards, {len(T)} fetched, {n / 1e6:.0f} MB", flush=True)
if __name__ == "__main__":
    o, v, l, *b = sys.argv[1:]
    if b == ["-"]: b = sys.stdin.read().split()
    fetch(o, v, l, "all" if b == ["all"] else [tuple(map(int, t.split(","))) for t in b]); fetch(o, v, 5, "all")
