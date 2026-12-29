"""fetch.py OUT [--threads N (6)] JOB...: resumable mirror of parts of public zarrs. JOB: NAME:LEVEL:z0,y0,x0,z1,y1,x1 (voxels of that level;
"all" for the whole level), NAME one of ct, sA (student-v12A), v3 (v3-78k-fullsup), sAq, v3q (their +-1 copies). Whole chunks (v2) or shards (v3) are copied as stored to
OUT/NAME/LEVEL, so nt_arr reads them in place; what the server lacks (404: all zero) is listed in OUT/NAME/LEVEL/absent.txt. A chunk
neither there nor in absent.txt was not fetched: it reads as zero but means nothing (see tools/prep.py)."""
import json, os, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
S = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-"
SRC = {"ct": "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
       "sA": S + "20260926084000-student-v12A-25000-c7766be9-L1.zarr", "v3": S + "20260428123845-v3-78k-fullsup.zarr"}
for k in ("sA", "v3"): SRC[k + "q"] = SRC[k].replace(".zarr", "-fast-q1-c64-v0.3.2.vcd3d.zarr")   # (+-1 a voxel, a third smaller)
def get(url, tries=8):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "zarr-fetch"}), timeout=60) as r:
                b = r.read()
                if len(b) != int(r.headers["Content-Length"]): raise OSError("short read")
                return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except OSError: pass
        time.sleep(min(2 ** t, 30))
    raise SystemExit("gave up on " + url)
def main():
    a = sys.argv[1:]; n = 6
    if "--threads" in a: i = a.index("--threads"); n = int(a[i + 1]); del a[i:i + 2]
    out, todo, mu, tot = a[0], [], threading.Lock(), [0, 0, time.time()]
    for j in a[1:]:
        name, lv, box = j.split(":"); url, d = f"{SRC[name]}/{lv}", f"{out}/{name}/{lv}"; os.makedirs(d, exist_ok=True)
        for m in (".zarray", "zarr.json"):
            if not os.path.exists(f"{d}/{m}") and (b := get(f"{url}/{m}")): open(f"{d}/{m}", "wb").write(b)
        v3 = os.path.exists(d + "/zarr.json"); M = json.load(open(d + ("/zarr.json" if v3 else "/.zarray")))
        sh, ch = M["shape"], M["chunk_grid"]["configuration"]["chunk_shape"] if v3 else M["chunks"]
        b = [0, 0, 0, *sh] if box == "all" else list(map(int, box.split(",")))
        gone = set(open(d + "/absent.txt").read().split()) if os.path.exists(d + "/absent.txt") else set()
        R = [range(max(b[i], 0) // ch[i], (min(b[3 + i], sh[i]) + ch[i] - 1) // ch[i]) for i in range(3)]
        for z in R[0]:
            for y in R[1]:
                for x in R[2]:
                    k = ("c/" if v3 else "") + f"{z}/{y}/{x}"
                    if k not in gone and not os.path.exists(f"{d}/{k}"): todo.append((url, d, k))
    todo = list(dict.fromkeys(todo)); print(len(todo), "to fetch", flush=True)
    def one(t):
        url, d, k = t; b = get(f"{url}/{k}")
        with mu:
            if b is None: open(d + "/absent.txt", "a").write(k + "\n")
            tot[0] += 1; tot[1] += len(b or b"")
            if tot[0] % 32 == 0 or tot[0] == len(todo): print(f"{tot[0]}/{len(todo)} {tot[1] / 1e6:.0f} MB {tot[1] / 1e6 / (time.time() - tot[2]):.1f} MB/s", flush=True)
        if b is not None:
            os.makedirs(os.path.dirname(f"{d}/{k}"), exist_ok=True); open(f"{d}/{k}.part", "wb").write(b); os.replace(f"{d}/{k}.part", f"{d}/{k}")
    with ThreadPoolExecutor(n) as ex: list(ex.map(one, todo))
main()
