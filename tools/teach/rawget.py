"""rawget.py SHEETS SCROLL/VOLUME.zarr OUT [SHEET,...]: the organisers' raw scan (s3 vesuvius-challenge-open-data, zarr v2, chunks of 128^3, not compressed) round our sheets: every chunk (of level 0) within 16 voxels of a mesh node (enough for fragrun.py's 17 layers), into OUT/VOLUME.zarr/0. Resumable; a chunk the server does not have (404) is all zero.
Prints chunks, GB and seconds. COUNT=1: only counts. PART=k/N: every N-th chunk from the k-th, for several processes. LEVEL=N: that level (the sheets are then in its voxels, tools/teach/meshscale.py)."""
import json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np, tifffile
S, V, O = sys.argv[1:4]; v = V.split("/")[1]; LV = os.environ.get("LEVEL", "0"); U = f"https://vesuvius-challenge-open-data.s3.amazonaws.com/{V.split('/')[0]}/volumes/{v}/{LV}/"; D = f"{O}/{v}/{LV}"; os.makedirs(D, exist_ok=True)
def get(u):
    for t in range(6):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except Exception: pass
        time.sleep(2 ** t)
    raise SystemExit("gave up on " + u)
if not os.path.exists(D + "/.zarray"): t = f"{D}/.zarray.{os.getpid()}"; open(t, "wb").write(get(U + ".zarray")); os.replace(t, D + "/.zarray")
sh = np.array(json.load(open(D + "/.zarray"))["shape"]); K = set(); L = sys.argv[4].split(",") if len(sys.argv) > 4 else [l.split("\t")[0] for l in open(S + "/sheets.tsv").read().split("\n")[1:] if l]
for k in L:
    a = np.stack([tifffile.imread(f"{S}/{k}/{c}.tif") for c in "zyx"], -1).astype(float); a[(a <= 0).any(-1)] = np.nan
    for m in (a, (a[1:] + a[:-1]) / 2, (a[:, 1:] + a[:, :-1]) / 2):   # nodes and the middles between them (20 voxels apart)
        p = m[np.isfinite(m).all(-1)]
        for d in np.stack(np.meshgrid((-16, 0, 16), (-16, 0, 16), (-16, 0, 16), indexing="ij"), -1).reshape(-1, 3): K |= set(np.unique((np.clip(p + d, 0, sh - 1).astype(np.int64) // 128) @ (1 << 40, 1 << 20, 1)).tolist())
K = {(k >> 40, k >> 20 & 0xfffff, k & 0xfffff) for k in K}
if os.environ.get("COUNT"): print(len(K), "chunks, at most %.1f GB" % (len(K) * 128 ** 3 / 1e9)); raise SystemExit
PA = list(map(int, os.environ.get("PART", "0/1").split("/"))); T = [k for k in sorted(K)[PA[0]::PA[1]] if not os.path.exists(f"{D}/%d/%d/%d" % k)]; t0 = time.time()
def one(k):
    b = get(U + "%d/%d/%d" % k)
    if b is None: return 0
    f = f"{D}/%d/%d/%d" % k; os.makedirs(os.path.dirname(f), exist_ok=True); open(f + ".t", "wb").write(b); os.rename(f + ".t", f); return len(b)
with ThreadPoolExecutor(64) as e: n = sum(e.map(one, T))
print(len(K), "chunks,", len(T), "asked for, %.2f GB in %.0f s" % (n / 1e9, time.time() - t0))
