"""sizes.py OUT.tsv: bytes of every shard of the 9.6 um CT (dl.ash2txt volcomp level 2) and of the teachers at that grid (S3 listings)"""
import re, sys, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
V = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/c/"
S = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"; I = "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-"
def head(k):
    for t in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(V + k, method="HEAD", headers={"User-Agent": "zarr-fetch"}), timeout=30) as r: return k, int(r.headers["Content-Length"])
        except urllib.error.HTTPError as e:
            if e.code == 404: return k, 0
        except OSError: pass
    return k, -1
f = open(sys.argv[1], "w", newline="\n")
with ThreadPoolExecutor(8) as ex: ct = list(ex.map(head, [f"{z}/{y}/{x}" for z in range(19) for y in range(8) for x in range(8)]))
for k, n in ct: f.write(f"ct\t{k}\t{n}\n")
print("ct", sum(n > 0 for _, n in ct), "shards", sum(n for _, n in ct) / 1e9, "GB; failed", sum(n < 0 for _, n in ct))
Q = "-fast-q1-c64-v0.3.2.vcd3d.zarr/"
for name, p in (("sAq", "20260926084000-student-v12A-25000-c7766be9-L1" + Q + "1/c/"), ("v3q", "20260428123845-v3-78k-fullsup" + Q + "2/c/"),
                ("sA", "20260926084000-student-v12A-25000-c7766be9-L1.zarr/1/"), ("v3", "20260428123845-v3-78k-fullsup.zarr/2/")):
    tok, n, b = "", 0, 0
    while True:
        x = urllib.request.urlopen(f"{S}?list-type=2&prefix={quote(I + p)}" + (f"&continuation-token={quote(tok, safe='')}" if tok else ""), timeout=60).read().decode()
        for k, s in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", x): n += 1; b += int(s); f.write(f"{name}\t{k[len(I + p):]}\t{s}\n")
        m = re.search(r"<NextContinuationToken>(.*?)<", x)
        if not m: break
        tok = m[1]
    print(name, n, "objects", b / 1e9, "GB", flush=True)
