"""ct.py: the pieces of 64^3 of a packed scan (the bucket's ...-fast-q1-c64-*.vcd3d.zarr, voxel for voxel the plain scan) that a set of places needs, by byte ranges, each a file of its own: a zarr v3 with chunks of 64^3, which nt_arr (tools/zr.py) reads.
get(url, dir, K, threads): K rows of z y x of pieces. Resumable; a piece the scan does not hold is no file (it reads as 0) and stands in none.txt. PHerc1756p comes from the volcomp mirror (inner chunks of 128^3, q 1): the same way, its own chunk size."""
import http.client, json, os, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; PACK = "-fast-q1-c64-v0.3.2.vcd3d.zarr"; ASH = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
TL = threading.local(); MU = threading.Lock(); GOT = [0, 0]
def ask(u, h, wait=60):   # wait: seconds without a byte
    x = urllib.parse.urlsplit(u); c = getattr(TL, "c", None)
    if c is None or TL.h != x.netloc: c = TL.c = http.client.HTTPSConnection(x.netloc, timeout=wait); TL.h = x.netloc
    c.timeout = wait; c.sock and c.sock.settimeout(wait)
    try: c.request("GET", x.path, headers=h); r = c.getresponse(); return r.status, r.read()
    except BaseException: c.close(); TL.c = None; raise
class Gate:
    """no more connections at once than the file STREAMS_FILE (/root/streams) says, a number that may change while we run: the server is everybody's, and it answered after half a minute with 1,000 of ours open. No file: no bound"""
    F = os.environ.get("STREAMS_FILE", "/root/streams")
    def __init__(s): s.c = threading.Condition(); s.open = {}; s.busy = set(); s.n = 0; s.at = 0
    def most(s):
        if time.time() - s.at > 2:
            s.at = time.time()
            try: s.n = max(1, int(open(s.F).read()))
            except (OSError, ValueError): s.n = 0
        return s.n or 1 << 30
    def drop(s, t): c = s.open.pop(t); c and c.close()   # (its thread connects anew when it needs to)
    def __enter__(s):
        me = threading.get_ident()
        with s.c:
            while True:
                if me in s.open and len(s.open) > s.most(): s.drop(me)
                if me in s.open or len(s.open) < s.most(): break
                i = next((t for t in s.open if t not in s.busy), None); s.c.wait(1) if i is None else s.drop(i)
            s.open.setdefault(me, None); s.busy.add(me)
    def __exit__(s, *_):
        me = threading.get_ident()
        with s.c: s.open[me] = getattr(TL, "c", None); s.busy.discard(me); s.c.notify()
GATE = Gate()
def pace(n):   # at most as many MB a second as the file LINE_FILE (/root/line.mbs) says, a number that may change while we run, for all programs of this machine that ask together, over ten seconds' mean: whoever has got n bytes waits here for its turn. No file: no bound
    try: r = max(.1, float(open(os.environ.get("LINE_FILE", "/root/line.mbs")).read())) * 1e6
    except (OSError, ValueError): return
    import fcntl
    with open("/tmp/line.pace", "a+") as f: fcntl.flock(f, fcntl.LOCK_EX); f.seek(0); now = time.time(); t = max(float(f.read() or 0), now - 10) + n / r; f.seek(0); f.truncate(); f.write(repr(t))
    if t > now: time.sleep(t - now)
WAIT = 12, 12, 20, 30, 60   # (seconds without a byte before a try is given up: a dropped connection cost a full minute each time, a quarter of a strip's fetching, 30 December 2026; the later tries wait longer, for a slow server)
def fetch(u, r=None, n=None):
    for t in range(12):
        try:
            with GATE: c, b = ask(u, {"Range": "bytes=" + r, "User-Agent": "python"} if r else {"User-Agent": "python"}, WAIT[min(t, 4)]); pace(len(b))
            if c in (200, 206) and (n is None or len(b) == n):
                with MU: GOT[0] += 1; GOT[1] += len(b)
                return b
            if c in (403, 404): return None
        except (OSError, http.client.HTTPException): pass
        time.sleep(min(20, 1 + 2 * t))
    raise SystemExit("cannot read " + u)
def url(scan):   # the corpus' link to a plain array -> the packed copy
    if "ash2txt" in scan: return scan.rstrip("/")
    return scan.rstrip("/").replace(".zarr/", PACK + "/")
own = lambda f: f"{f}.{os.getpid()}.{threading.get_ident()}.t"   # (a name of its own for a file being written: several programs may fill one folder)
def shared(u, top="/root/scan"):   # one copy of a scan for everybody on a rented machine (29 December 2026): everyone adds, nobody deletes. Named after the copy and level that are read: they differ in their chunks
    n, _, l = u.rstrip("/").partition(".zarr"); assert _ and l[1:].isdigit() or l == "", "no volume: " + u; return f"{top}/{n.split('/')[-1]}.zarr" + ("" if l in ("", "/0") else "-level" + l[1:])
def meta(u, d):
    m = json.loads(fetch(u + "/zarr.json")); c = m["codecs"][0]["configuration"]; n = c["chunk_shape"][0]; N = m["chunk_grid"]["configuration"]["chunk_shape"][0] // n
    if not os.path.exists(d + "/zarr.json"): os.makedirs(d, exist_ok=True); json.dump(dict(shape=m["shape"], data_type="uint8", chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[n] * 3)), chunk_key_encoding=dict(name="default", configuration=dict(separator="/")), fill_value=0, codecs=c["codecs"], attributes={}, zarr_format=3, node_type="array"), g := open(own(d + "/zarr.json"), "w")); g.close(); os.replace(g.name, d + "/zarr.json")
    return m["shape"], n, N
def get(u, d, K, threads=64):
    sh, n, N = meta(u, d); K = np.unique(np.asarray(K), axis=0); K = K[((K >= 0) & (K * n < sh)).all(1)]; S = {}
    for k in map(tuple, K.tolist()):
        if not os.path.exists(f"{d}/c/%d/%d/%d" % k): S.setdefault(tuple(v // N for v in k), []).append(k)
    def index(s): return s, fetch(u + "/c/%d/%d/%d" % s, f"-{N ** 3 * 16 + 4}", N ** 3 * 16 + 4)
    with ThreadPoolExecutor(threads) as e:
        J = []
        for s, x in e.map(index, S):
            if x is None: continue
            I = np.frombuffer(x[:-4], "<u8").reshape(N, N, N, 2); R = sorted((int(o), int(l), k) for k in S[s] for o, l in [I[tuple(v % N for v in k)]] if o != 2 ** 64 - 1); g = []
            for r in R:   # neighbours in the file in one request
                if g and r[0] - (g[-1][0] + g[-1][1]) < 1 << 15 and r[0] + r[1] - g[0][0] < 1 << 23: g.append(r)
                else:
                    if g: J.append((s, g))
                    g = [r]
            if g: J.append((s, g))
        def one(j):
            s, g = j; a = g[0][0]; e_ = g[-1][0] + g[-1][1]; b = fetch(u + "/c/%d/%d/%d" % s, f"{a}-{e_ - 1}", e_ - a)
            for o, l, k in g: f = f"{d}/c/%d/%d/%d" % k; os.makedirs(os.path.dirname(f), exist_ok=True); t = own(f); open(t, "wb").write(b[o - a:o - a + l]); os.replace(t, f)
            return len(g)
        got = sum(e.map(one, J))
    return len(K), got
def plain(a):
    """the pieces k of a folder d (their plain copy: folder r), neighbours in one block of 256^3, decoded once: r holds them as plain bytes (the packed ones take 6 ms each, and every patch and cell round them would decode them again)"""
    d, r, K = a; from zr import read; m = json.load(open(d + "/zarr.json")); n, sh = m["chunk_grid"]["configuration"]["chunk_shape"][0], m["shape"]; q = 256 // n; lo = np.array(K[0]) // q * q * n; e = np.minimum(256, np.array(sh) - lo); V = None
    for k in K:
        s = "/c/%d/%d/%d" % tuple(k)
        if not os.path.exists(d + s): continue
        if V is None: V = np.zeros((256,) * 3, np.uint8); V[:e[0], :e[1], :e[2]] = read(d, *map(int, lo), *map(int, e))
        o = np.array(k) * n - lo; os.makedirs(os.path.dirname(r + s), exist_ok=True); f = f"{r}{s}.{os.getpid()}.t"; open(f, "wb").write(V[o[0]:o[0] + n, o[1]:o[1] + n, o[2]:o[2] + n].tobytes()); os.replace(f, r + s)   # (whole or not at all: a run begun again takes what is there)
def blocks(d, r, K):
    """the jobs for plain(), and r's description"""
    m = json.load(open(d + "/zarr.json")); n = m["chunk_grid"]["configuration"]["chunk_shape"][0]; G = {}; [G.setdefault(tuple(v // (256 // n) for v in k), []).append(k) for k in map(tuple, np.unique(np.asarray(K), axis=0).tolist()) if min(k) >= 0 and all(v * n < s for v, s in zip(k, m["shape"]))]
    os.makedirs(r, exist_ok=True); m["codecs"] = [dict(name="bytes", configuration=dict(endian="little"))]; f = f"{r}/zarr.json"; t = own(f)
    with open(t, "w") as g: json.dump(m, g)
    os.replace(t, f); return [(d, r, v) for v in G.values()]   # (whole or not at all: other chunks of the box are being read from r)
