"""punch.py KEEP... [--do]: (Linux) level 0 of the scans under $SCANS without what no window needs: KEEP are lists for src/first24.c (the chunks of 128^3 their cubes read, 32 voxels of margin, as havit.py counts them) and need.py's SCAN.chunks. In volcomp's shards
all else but the index is punched out (the file keeps its size and its offsets), of a plain scan the chunks' files go; SCAN.done then names what is left, so that havit.py and fetch.py know. Without --do it only counts. A scan that no KEEP names is not touched."""
import sys, os, re, glob, collections, ctypes, json, numpy as np
from concurrent.futures import ThreadPoolExecutor
S = os.environ.get("SCANS", "/root/scans"); DO = "--do" in sys.argv; KEEP = [a for a in sys.argv[1:] if a != "--do"]; C = ctypes.CDLL(None, use_errno=True); need = collections.defaultdict(set)
ONLY = set(filter(None, os.environ.get("ONLY", "").split(",")))
for f in KEEP:
    if f.endswith(".chunks"): need[os.path.basename(f)[:14]] |= {tuple(map(int, l.split())) for l in open(f) if l.strip()}; continue
    for l in open(f):
        w = l.split(); i = re.search(r"/(20\d{12})-", w[4])
        if not i: continue
        o = np.array(w[:3], int); d = int(w[3]); a = np.maximum(o - 32, 0) // 128; e = (o + d + 31) // 128
        need[i[1]] |= {(z, y, x) for z in range(a[0], e[0] + 1) for y in range(a[1], e[1] + 1) for x in range(a[2], e[2] + 1)}
def shard(a):
    f, k, N, K = a; n = os.path.getsize(f); h = os.open(f, os.O_RDWR); t = 16 * N**3 + 4; I = np.frombuffer(os.pread(h, t, n - t)[:-4], "<u8").reshape(N, N, N, 2); R = [(n - t, n)]
    for c in K:
        o, m = (int(v) for v in I[c]);
        if o != 2**64 - 1: R.append((o, o + m))
    R.sort(); at = 0; b0 = os.fstat(h).st_blocks
    for o, e in R:
        a, b = (at + 4095) // 4096 * 4096, o // 4096 * 4096
        if b > a and DO and C.fallocate(h, 3, ctypes.c_int64(a), ctypes.c_int64(b - a)): raise SystemExit("punch: " + os.strerror(ctypes.get_errno()))
        at = max(at, e)
    r = (b0 - os.fstat(h).st_blocks) * 512; kept = sum(e - o for o, e in R); os.close(h); return r if DO else max(0, b0 * 512 - kept)
T = 0
for z in sorted(glob.glob(S + "/20*.zarr")):
    i = os.path.basename(z)[:14]; K = need.get(i)
    if not K or (ONLY and i not in ONLY): continue
    j = z + "/0/zarr.json"; g = 0
    if os.path.exists(j):
        m = json.load(open(j)); N = m["chunk_grid"]["configuration"]["chunk_shape"][0] // 128; B = collections.defaultdict(list)
        for c in K: B[tuple(v // N for v in c)].append(tuple(v % N for v in c))
        J = []
        for r, _, F in os.walk(z + "/0/c"):
            for f in F: k = tuple(int(v) for v in re.split(r"[/.]", os.path.relpath(os.path.join(r, f), z + "/0/c"))); J.append((os.path.join(r, f), k, N, B.get(k, [])))
        with ThreadPoolExecutor(8) as e: g = sum(e.map(shard, J))
    else:
        for r, _, F in os.walk(z + "/0"):
            for f in F:
                q = os.path.relpath(os.path.join(r, f), z + "/0").split("/")
                if len(q) == 3 and all(v.isdigit() for v in q) and tuple(map(int, q)) not in K:
                    g += os.path.getsize(os.path.join(r, f))
                    if DO: os.unlink(os.path.join(r, f))
    if DO and os.path.exists(z + ".done"):
        L = [l for l in open(z + ".done") if l.strip() and tuple(map(int, l.split())) in K]; open(z + ".done.new", "w").writelines(L); os.replace(z + ".done.new", z + ".done")
    T += g; print(i, "%d chunks wanted, %.1f GB %s" % (len(K), g / 1e9, "gone" if DO else "would go"), flush=True)
print("%.0f GB" % (T / 1e9), "PUNCHED" if DO else "")
