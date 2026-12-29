"""l4.py SCROLL VOLUME LEVEL Z0C Z1C OUT [--reserved-read]: chunks z0c..z1c-1 of a level of the organisers' plain zarr (raw 128^3), none at or over the bar unless --reserved-read is given (unwrapping and reading only, never training or any choice: docs/wsm.md, "Above the bar"); then OUT must have RESERVED in its name"""
import os, sys, urllib.request as u, urllib.error as ue, json, numpy as np, concurrent.futures as C
RR = "--reserved-read" in sys.argv; s, v, lv, a, b, out = [q for q in sys.argv[1:] if q != "--reserved-read"][:6]; assert not RR or "RESERVED" in os.path.basename(out); lv, a, b = int(lv), int(a), int(b); B = f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{s}/volumes/{v}/{lv}/"
bar = {l.split("\t")[0]: l.split("\t")[2] for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/reserved.tsv")) if l[0].isdigit()}[v.split("-")[0]]; assert RR or b * 128 << lv <= int(bar), (b * 128 << lv, bar)
m = json.load(u.urlopen(B + ".zarray", timeout=60)); n = m["shape"]; assert m["compressor"] is None and m["chunks"] == [128] * 3; ny, nx = [-(-q // 128) for q in n[1:]]; A = np.zeros(((b - a) * 128, ny * 128, nx * 128), "u1"); got = [0]
def g(k):
    for t in range(6):
        try: d = u.urlopen(B + "%d/%d/%d" % k, timeout=120).read(); break
        except ue.HTTPError as e:
            if e.code in (403, 404): return
        except Exception: pass
    else: raise SystemExit(k)
    z, y, x = k; A[(z - a) * 128:(z - a + 1) * 128, y * 128:y * 128 + 128, x * 128:x * 128 + 128] = np.frombuffer(d, "u1").reshape(128, 128, 128); got[0] += len(d)
with C.ThreadPoolExecutor(16) as e: list(e.map(g, [(z, y, x) for z in range(a, b) for y in range(ny) for x in range(nx)]))
A = A[:, :n[1], :n[2]]; np.save(out, A); print(out, A.shape, got[0] / 1e6, "MB", "shape at 0:", n)
