"""rawcopy.py RESERVED.tsv LIST.tsv ITEM Q OUT [--raw]: (on the ink machine; numpy) the chunks of 128^3 of ITEM's scan that crops round its labels can reach (each cell with 1 / 200 known, and its 26 neighbours), from the organisers' open bucket, written as volcomp at Q into
OUT/VOLUME.zarr/LEVEL (out/recode); the volcomp mirror's copies are at q 8, which costs ink (docs/ink3d.md). Source: the bucket's packed copy (…-fast-q1-c64-v0.3.2.vcd3d.zarr, voxel for voxel the raw scan: checked here on 6 chunks a scan), only the byte
ranges of the wanted 64^3 pieces; --raw: the raw scan itself, an object a chunk. A scan with a barred part (RESERVED.tsv) is always read raw, and no chunk that reaches the barred z is asked for: the run ends before the first request if one is in the list, and
every object asked for is written to OUT/VOLUME.fetched. Resumable."""
import http.client, json, os, re, shutil, struct, subprocess, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from zr import read; from reserved import table
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; PACK = "-fast-q1-c64-v0.3.2.vcd3d.zarr"; GOT = [0, 0]; MU = threading.Lock(); ONE = threading.Lock()
TL = threading.local()
def ask(u, h, method="GET"):
    """one request over this thread's own kept connection: status, headers, body"""
    x = urllib.parse.urlsplit(u); c = getattr(TL, "c", None)
    if c is None or TL.h != x.netloc: c = TL.c = http.client.HTTPSConnection(x.netloc, timeout=60); TL.h = x.netloc
    try: c.request(method, x.path, headers=h); r = c.getresponse(); return r.status, r.headers, r.read()
    except BaseException: c.close(); TL.c = None; raise
def get(u, lo=None, n=None, last=None, miss=False, size=False):
    h = {"Range": f"bytes={lo}-{lo + n - 1}"} if n else {"Range": f"bytes=-{last}"} if last else {}
    for t in range(12):
        try:
            code, head, b = ask(u, h, "HEAD" if size else "GET")
            if code in (200, 206):
                if size: return int(head["Content-Length"])
                if n and len(b) != n or last and len(b) != last: raise OSError("short")
                with MU: GOT[0] += 1; GOT[1] += len(b)
                return b
            if code in (403, 404) and miss: return None
            if code not in (500, 503, 429): raise SystemExit(f"rawcopy: {u}: {code}")
        except (OSError, http.client.HTTPException): pass
        time.sleep(1 + 2 * t)
    raise SystemExit("rawcopy: cannot read " + u)
def cells(c8):
    s = json.load(open(c8 + "/.zarray"))["shape"]; q = [(v + 15) // 16 for v in s]; a = np.zeros([16 * v for v in q], np.uint8); a[:s[0], :s[1], :s[2]] = read(c8, 0, 0, 0, *s); k = (a > 0).reshape(q[0], 16, q[1], 16, q[2], 16).sum((1, 3, 5)) >= 4096 / 200; n = k.sum()
    for i in range(3): p = np.pad(k, [(1, 1) if j == i else (0, 0) for j in range(3)]); m = p.shape[i]; k = np.take(p, range(m - 2), i) | np.take(p, range(1, m - 1), i) | np.take(p, range(2, m), i)
    return int(n), k
def rawset(d, K, base, shape):
    """the raw scan's own chunks, as a zarr v2"""
    os.makedirs(d, exist_ok=True); json.dump(dict(zarr_format=2, shape=shape, chunks=[128] * 3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None, dimension_separator="/"), open(d + "/.zarray", "w"))
    def one(k):
        b = get(base + "/%d/%d/%d" % k, miss=True)
        if b is None: return 1
        if len(b) != 128 ** 3: raise SystemExit("rawcopy: a raw chunk of another size")
        os.makedirs(f"{d}/{k[0]}/{k[1]}", exist_ok=True); open(f"{d}/%d/%d/%d" % k, "wb").write(b); return 0
    with ThreadPoolExecutor(64) as e: return sum(e.map(one, K))
def packset(d, s, K, base, meta):
    """the packed copy's shard s as a sparse file that holds the index and the wanted pieces alone"""
    c = json.loads(meta)["chunk_grid"]["configuration"]["chunk_shape"][0] // 64   # pieces of 64^3 along a shard: 16 at level 0, 8 at level 2
    u = base + "/c/%d/%d/%d" % s; x = get(u, last=c ** 3 * 16 + 4, miss=True)
    if x is None: return False
    n = get(u, size=True); I = np.frombuffer(x[:-4], "<u8").reshape(c, c, c, 2); R = []
    for k in K:
        z, y, x0 = (2 * (v % (c // 2)) for v in k)
        for o, m in I[z:z + 2, y:y + 2, x0:x0 + 2].reshape(-1, 2):
            if o != 2 ** 64 - 1: R.append((int(o), int(m)))
    R.sort(); J = []
    for o, m in R:
        if J and o - J[-1][1] < 1 << 16 and o + m - J[-1][0] < 1 << 25: J[-1][1] = max(J[-1][1], o + m)
        else: J.append([o, o + m])
    f = d + "/c/%d/%d/%d" % s; os.makedirs(os.path.dirname(f), exist_ok=True); open(d + "/zarr.json", "w").write(meta); h = os.open(f, os.O_RDWR | os.O_CREAT); os.ftruncate(h, n); os.pwrite(h, x, n - len(x))
    with ThreadPoolExecutor(16) as e: list(e.map(lambda r: os.pwrite(h, get(u, r[0], r[1] - r[0]), r[0]), J))
    os.close(h); return True
def recode(src, q, out, K):
    with ONE: r = subprocess.run([H + "/../out/recode", src, q, out, os.environ.get("JOBS", "8")], input="".join("%d %d %d\n" % k for k in K), capture_output=True, text=True, env=dict(os.environ, NT_READ_THREADS="1"))   # (the machine's cores belong to the training)
    if r.returncode: raise SystemExit("rawcopy: " + r.stdout + r.stderr)
    return r.stdout.strip()
def main():
    raw = "--raw" in sys.argv; res, lst, item, q, out = [a for a in sys.argv[1:] if a != "--raw"]; w = next(l.rstrip("\n").split("\t") for l in open(lst) if l.startswith(item + "\t")); vol, lv = w[1].rstrip("/").split("/")[-2:]; sid = vol.split("-")[0]; sc, first, l0 = table(res)[sid]
    if first == 0 or lv != l0: raise SystemExit("rawcopy: barred, or another level")
    n, k = cells(w[8].split(",")[1]); K = [tuple(map(int, v)) for v in np.argwhere(k)]; top = (max(v[0] for v in K) + 1) * 128; raw = raw or first is not None
    if first is not None and top > first: raise SystemExit(f"rawcopy: {item}: chunks up to z {top}, barred from {first}")
    base = f"{B}{sc}/volumes/{vol}/{lv}"; pack = base.replace(".zarr/", PACK + "/"); shape = json.loads(get(base + "/.zarray"))["shape"]; assert shape == json.load(open(f"{w[1]}/zarr.json"))["shape"], "not the grid of our copy"
    K = [v for v in K if all(128 * v[i] < shape[i] for i in range(3))]; dst = f"{out}/{vol}/{lv}"; os.makedirs(dst, exist_ok=True); tmp = f"{out}/tmp-{item}"; print(f"{item}: {sc} {vol} level {lv}, {n} cells, {len(K)} chunks up to z {top}" + (f", barred from {first}" if first else "") + (", raw" if raw else ", packed"), flush=True)
    r = np.random.default_rng(7); P = [K[i] for i in r.permutation(len(K))[:12]]; S = {}
    for v in K: S.setdefault(tuple(c // 8 for c in v), []).append(v)
    if not raw: meta = get(pack + "/zarr.json").decode(); same = 0
    log = open(f"{out}/{vol}.fetched", "a"); t0 = time.time(); done = 0
    def shard(s):
        nonlocal done, same
        L = [v for v in S[s] if not os.path.exists(f"{dst}/c/%d/%d/%d" % v)]; d = f"{tmp}/%d-%d-%d" % s
        if L:
            shutil.rmtree(d, ignore_errors=True)   # (this shard's own scratch)
            if raw: miss = rawset(d, L, base, shape); ok = miss < len(L)
            else:
                os.makedirs(d); ok = packset(d, s, L, pack, meta)
                for v in [v for v in P if v in L]:   # the packed copy against the raw scan
                    a = get(base + "/%d/%d/%d" % v, miss=True); a = np.zeros(128 ** 3, np.uint8) if a is None else np.frombuffer(a, np.uint8); b = read(d, *(128 * c for c in v), 128, 128, 128).ravel() if ok else np.zeros(128 ** 3, np.uint8)
                    if not np.array_equal(a, b): raise SystemExit(f"rawcopy: {item} {v}: the packed copy is not the raw scan, largest difference {abs(a.astype(int) - b).max()}")
                    with MU: same += 1
            m = recode(d, q, dst, L) if ok else "nothing there"; shutil.rmtree(d, ignore_errors=True)
            with MU: log.write("".join("%d %d %d\n" % v for v in L)); log.flush(); done += len(L); print(f"  shard {s}: {m}; {done} of {len(K)}, {GOT[1] / 1e9:.1f} GB, {time.time() - t0:.0f} s", flush=True)
    with ThreadPoolExecutor(1 if raw and len(K) < 3000 else 5) as e: list(e.map(shard, sorted(S)))
    if os.path.isdir(tmp): os.rmdir(tmp)
    F = [tuple(map(int, l.split())) for l in open(f"{out}/{vol}.fetched")]; print(f"{item}: DONE; " + ("" if raw else f"{same} chunks compared with the raw scan, all the same; ") + f"{GOT[0]} requests, {GOT[1] / 1e9:.2f} GB, {time.time() - t0:.0f} s; highest voxel ever asked for: z {(max(v[0] for v in F) + 1) * 128 - 1}" + (f", barred from {first}" if first else ""), flush=True)
if __name__ == "__main__": main()
