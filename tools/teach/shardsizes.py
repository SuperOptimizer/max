"""shardsizes.py SCROLL SCAN.zarr SHEETS OUT.tsv [MARGIN (180)]: the shards of a volcomp scan that lie within MARGIN voxels of our sheets, for the training machine: path, tab, bytes, or absent where the server has none (all zero there)"""
import os, subprocess, sys, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
S, V, D, O = sys.argv[1:5]; M = sys.argv[5] if len(sys.argv) > 5 else "180"; U = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{S}/volumes/{V}/0/"; subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sheetshards.py"), D, O + ".boxes", M], check=True, stdout=subprocess.DEVNULL)
def f(l):
    k = "c/%d/%d/%d" % tuple(int(v) // 1024 for v in l.split(",")[:3])
    for t in range(5):
        try: return "0/%s\t%s" % (k, urllib.request.urlopen(urllib.request.Request(U + k, method="HEAD", headers={"User-Agent": "zarr-fetch"}), timeout=60).headers["Content-Length"])
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return f"0/{k}\tabsent"
        except OSError: pass
    raise SystemExit("gave up on " + k)
with ThreadPoolExecutor(8) as e: R = list(e.map(f, [l for l in open(O + ".boxes") if l.strip()]))
open(O, "w", newline="\n").write("\n".join(R) + "\n"); os.remove(O + ".boxes"); print(S, len(R), "shards, %.2f GB, %d absent" % (sum(int(r.split("\t")[1]) for r in R if r[-1] != "t") / 1e9, sum(r[-1] == "t" for r in R)))
