"""rawup.py SCROLLDIR OUT [Z0 Z1]: the chunks lay.sh reads (OUT/z_y_x: every second voxel, 128^3, where the papyrus mask, widened by 32 voxels, has something; halve.py makes the same beside the tiles) for a machine that never had the scan: from level 1 of our uploaded copy (zarr v3, shards of 1024^3 of chunks of 128^3, volcomp q 1). pkg/SCROLL.json: "l1" (level 3 where the scan was read at level 2), or "url" with /1/ for /0/.
Of each shard only the chunks below the bar are asked for, by byte range. Z0 Z1: only these rows of chunks. OUT/up.done at the end. L1ONLY=1: only the shards (w/l1), for another machine whose line is slow (rawahead2.sh)"""
import sys, os, json, struct, subprocess, time, http.client, urllib.request, urllib.error, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import maximum_filter
D, O = sys.argv[1:3]; os.chdir(D); S = os.path.basename(os.getcwd()); C = json.load(open(f"pkg/{S}.json")); U = C.get("l1") or C["url"].replace(".zarr/0/", ".zarr/1/"); assert "l1" in C or ".zarr/1/" in U; assert "/volcomp/" in U, "no uploaded copy named"; BAR = C.get("bar_lifted_to", C["bar"]); os.makedirs(O, exist_ok=True); L = "w/l1/"; os.makedirs(L, exist_ok=True); SHM = os.environ.get("SHM", "/dev/shm/" + S); os.makedirs(SHM, exist_ok=True)
f = open("mask.bin", "rb"); h = f.readline().split(); r = 256 // int(h[1]); M = maximum_filter(np.frombuffer(f.read(), "u1").reshape([int(v) for v in h[2:5]]), 5); P = np.pad(M, [(0, -s % r) for s in M.shape]); want = P.reshape(P.shape[0] // r, r, P.shape[1] // r, r, P.shape[2] // r, r).max((1, 3, 5)) > 0
K = np.argwhere(want); K = K[(K[:, 0] + 1) * 256 <= BAR]; K = K[(K[:, 0] >= int(sys.argv[3])) & (K[:, 0] < int(sys.argv[4]))] if len(sys.argv) > 4 else K; T = [0x82F63B78 if i else 0 for i in (0, 1)]; got = [0]
def crc(b):
    c = 0xFFFFFFFF
    for v in b:
        c ^= v
        for _ in range(8): c = c >> 1 ^ T[c & 1]
    return c ^ 0xFFFFFFFF
def get(p, a=None):   # bytes a[0] .. a[1] - 1, or the last -a; None: not there
    for i in range(20):
        try:
            with urllib.request.urlopen(urllib.request.Request(U + p, headers={"User-Agent": "wsm-bench", **({} if a is None else {"Range": f"bytes={a}" if isinstance(a, int) else f"bytes={a[0]}-{a[1] - 1}"})}), timeout=120) as q:
                b = q.read(); assert a is None or q.status == 206 and len(b) == (-a if isinstance(a, int) else a[1] - a[0]); got[0] += len(b); return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
            time.sleep(2 + i)
        except (OSError, AssertionError, http.client.HTTPException): time.sleep(2 + i)   # IncompleteRead is no OSError: it ended the whole run on a slow line
    raise SystemExit(f"rawup: {p} not fetched")
def shard(s):   # the wanted chunks of one shard as a shard of its own
    p = "c/%d/%d/%d" % tuple(s)
    if os.path.exists(L + p) or os.path.exists(L + p + ".no"): return
    os.makedirs(os.path.dirname(L + p), exist_ok=True); b = get(p, -8196)
    if b is None: open(L + p + ".no", "w").close(); return
    I = np.frombuffer(b[:8192], "<u8").reshape(8, 8, 8, 2); N = np.full((8, 8, 8, 2), 2 ** 64 - 1, "<u8"); W = [tuple(k % 8) for k in K if (k // 8 == s).all() and I[tuple(k % 8)][0] != 2 ** 64 - 1]; W.sort(key=lambda k: I[k][0]); R = []
    for k in W:
        a, e = int(I[k][0]), int(I[k][0] + I[k][1])
        if R and a - R[-1][1] < 1 << 18: R[-1][1] = max(R[-1][1], e); R[-1][2].append(k)
        else: R.append([a, e, [k]])
    with open(L + p + ".part", "wb") as f:
        for a, e, ks in R:
            for a1 in range(a, e, 1 << 24): f.write(get(p, (a1, min(e, a1 + (1 << 24)))))
            for k in ks: N[k] = f.tell() - (e - int(I[k][0])), I[k][1]
        f.write(N.tobytes()); f.write(struct.pack("<I", crc(N.tobytes())))
    os.replace(L + p + ".part", L + p)
t = time.time(); z = get("zarr.json"); J = json.loads(z); assert J["chunk_grid"]["configuration"]["chunk_shape"] == [1024] * 3 and J["codecs"][0]["configuration"]["chunk_shape"] == [128] * 3 and J["codecs"][0]["configuration"]["index_location"] == "end"; open(L + "zarr.json", "wb").write(z)
Q = np.unique(K // 8, axis=0)
with ThreadPoolExecutor(int(os.environ.get("LINES_", 8))) as e: list(e.map(shard, Q))   # at most 8 lines a machine to ash2txt (30 December 2026)
print(f"{len(K)} chunks of {len(Q)} shards, {got[0] / 1e9:.2f} GB in {time.time() - t:.0f} s", flush=True); "L1ONLY" in os.environ and sys.exit(); lo, hi = K.min(0), K.max(0) + 1; n = 0
for c in range(lo[0], hi[0]):   # a row of chunks at a time
    k = [q for q in K if q[0] == c and not os.path.exists(f"{O}/{c}_{q[1]}_{q[2]}")]
    if not k: continue
    s = [128, int(hi[1] - lo[1]) * 128, int(hi[2] - lo[2]) * 128]; B = f"{SHM}/l1.u8"; os.path.exists(B) and os.remove(B); subprocess.run(["nice", "bin/vcbox", L, str(c * 128), str(lo[1] * 128), str(lo[2] * 128), *map(str, s), B, "16"], check=True); A = np.memmap(B, "u1", "r", shape=tuple(s))
    def one(q): y, x = (q[1] - lo[1]) * 128, (q[2] - lo[2]) * 128; p = f"{O}/{c}_{q[1]}_{q[2]}"; A[:, y:y + 128, x:x + 128].tofile(p + ".part"); os.replace(p + ".part", p)
    with ThreadPoolExecutor(8) as e: list(e.map(one, k))
    n += len(k); del A; os.remove(B)
print(f"{n} chunks written, {time.time() - t:.0f} s", flush=True); len(sys.argv) > 4 or open(f"{O}/up.done", "w").close()
