"""joblinks.py JOB DIR: signed links (JSON on stdout, for getspot.py's stdin, never for a log) of the finished pieces of a rented job that DIR/look or DIR/in does not have yet: names, sizes and hashes from spot.py's done.tsv, so that the store is asked for these links alone and not for its whole list"""
import sys, os, json
from concurrent.futures import ThreadPoolExecutor
H = os.path.expanduser("~").replace(chr(92), "/"); sys.path.insert(0, H + "/max-wt/spot/tools/rent"); import spot
j, d = sys.argv[1:3]; have = lambda p: any(os.path.isdir(f"{d}/{k}/{p}") for k in ("look", "in")); L = []
for l in open(f"{H}/win/spot/jobs/{j}/done.tsv"):
    c = l.rstrip("\n").split("\t")
    if len(c) > 5 and not have(c[1]): L.append(dict(path=f"{j}/out/{c[1]}.tar.zst", size=int(c[4]), sha256=c[5]))
def one(f):
    try: return dict(f, url=spot.ST.link(f["path"]))
    except OSError: return None
with ThreadPoolExecutor(3) as e: print(json.dumps([f for f in e.map(one, L[:40]) if f]))
