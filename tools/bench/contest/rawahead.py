"""rawahead.py SCROLL KHI --reserved-read: the raw chunks (every second voxel, 128^3) that the whole strip of /root/SCROLL-whole-RESERVED will need from above the bar, fetched ahead slab by slab from the patches' centres; the lower part's chunks are linked from its own strip. onepiece.py fetch then asks only for what is still missing"""
import sys, os, json, time, numpy as np, urllib.request as R, urllib.error
from concurrent.futures import ThreadPoolExecutor
assert "--reserved-read" in sys.argv; S = sys.argv[1]; D = f"/root/{S}-whole-RESERVED"; O = f"{D}/lay/raw3"; os.makedirs(O, exist_ok=True); B = json.load(open(f"/root/pkg/{S}-RESERVED.json"))["raw"]; low = f"/root/{S}/lay/raw3"
def link():
    n = 0
    for f in os.listdir(low):
        if not f.endswith(".part") and not os.path.exists(f"{O}/{f}"): os.link(f"{low}/{f}", f"{O}/{f}"); n += 1
    print(time.strftime("%X", time.gmtime()), n, "chunks linked from below the bar", flush=True)
def get(k):
    f = f"{O}/{k[0]}_{k[1]}_{k[2]}"
    if os.path.exists(f): return 0
    for _ in range(8):
        try: b = R.urlopen(f"{B}/1/{k[0]}/{k[1]}/{k[2]}", timeout=60).read(); break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): b = b""; break
        except OSError: pass
    else: return 0
    open(f + ".part", "wb").write(b); os.replace(f + ".part", f); return len(b)
def wait(t):
    while not t(): time.sleep(5)
wait(lambda: os.path.exists(f"/root/{S}/lay/dirs.done")); link()
for k in range(1, int(sys.argv[2]) + 1):
    g = f"{D}/J/{k}.geo.npz"; wait(lambda: os.path.exists(g)); time.sleep(5); c = np.load(g)["c"]; q = [np.unique((np.maximum(c + d, 0).astype("i8") >> 7) @ np.array([1 << 20, 1 << 10, 1])) for d in np.array(np.meshgrid(*[(-10, 10)] * 3)).T.reshape(-1, 3)]; K = [(int(v) >> 20, int(v) >> 10 & 1023, int(v) & 1023) for v in np.unique(np.concatenate(q))]
    with ThreadPoolExecutor(24) as e: n = sum(e.map(get, K))
    print(time.strftime("%X", time.gmtime()), "slab", k, len(K), "chunks,", n >> 20, "MB fetched", flush=True)
wait(lambda: "LAY DONE" in open(f"/root/{S}/logs/layall.log").read()); link(); print("RAW AHEAD DONE", flush=True)
