"""seg0139.py OUT: what is wanted to choose where on 0139 the teachers run: for each published segment, its mesh in the 2.4 um scan (tools/stos.py Reg brings it to the 9.362 um one) and both nets' maps reduced 8 times (2.4 um canonical, 1.1 um). Fetches into OUT/NAME/."""
import gzip, json, os, sys, urllib.request, concurrent.futures as F
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; O = sys.argv[1]; S = json.load(gzip.open("dl/s3/metadata.json.gz"))["samples"]["PHerc0139"]["segments"]; J = []; T = {}
for g in S.values():
    p = [d["origins"][0]["path"].replace("s3://vesuvius-challenge-open-data/", "") for d in g["data"]]; n = g["long_id"]; m = [x for x in p if "on-20260102150214" in x]
    if not m: print("no 2.4 um mesh:", n); continue
    for f in ("x.tif", "y.tif", "z.tif", "meta.json"): J.append((m[0].rstrip("/") + "/" + f, f"{O}/{n}/fine/{f}"))
    for x in p:
        if "downsampled" in x: J.append((x, f"{O}/{n}/{'canon' if 'new_canon' in x else 'um1'}.jpg"))
    T[n] = [x for x in p if x.endswith(".tif") and "ink-detection" in x] + [x for x in p if "surface-volumes" in x and "20250728140407" in x]
os.makedirs(O, exist_ok=True); json.dump(T, open(O + "/full.json", "w"), indent=1)
def get(j):
    if os.path.exists(j[1]): return 0
    os.makedirs(os.path.dirname(j[1]), exist_ok=True)
    try: b = urllib.request.urlopen(B + urllib.request.quote(j[0]), timeout=120).read()
    except Exception as e: print(j[0], e); return 0
    open(j[1], "wb").write(b); return len(b)
def head(x): return int(urllib.request.urlopen(urllib.request.Request(B + x, method="HEAD"), timeout=60).headers["Content-Length"])
with F.ThreadPoolExecutor(8) as e:
    print("full canonical maps %.1f GB" % (sum(e.map(head, [x for v in T.values() for x in v if "new_canon" in x])) / 1e9)); print("fetched %.0f MB" % (sum(e.map(get, J)) / 1e6), len(T), "segments")
if "--full" in sys.argv:
    with F.ThreadPoolExecutor(3) as e: print("full maps %.0f MB" % (sum(e.map(get, [(x, f"{O}/{n}/canon.tif") for n, v in T.items() for x in v if "new_canon" in x])) / 1e6))
