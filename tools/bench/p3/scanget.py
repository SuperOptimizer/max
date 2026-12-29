"""scanget.py: the download of a sharded scan (zarr v3, public over HTTP) beside programs that read it: whole9.py's. The most urgent bytes first, at most N requests at once.
Scan(url, dir, side of a file in voxels, N, gate): need([((z, y, x), rows), ...], p) returns when these rows of chunks of these files are here; a call with a smaller p goes before all others, also for what they asked for already. Rows are counted along z inside a file; the files' other rows follow with p + .5, behind all that p = 0 and 1 ask for.
Files are fetched in pieces of 4 MB: alone, a file comes over one slow connection, the last ones of a list come alone, and an urgent row waits until the pieces under way are through. dir/c/z/y/x is a file that is whole, the same bytes as the server's; .no: the server has none. dir/now/ is the same scan to read from while files are under way: a file there has its full length and its index from the start, so a box of rows that are here reads right (nwc's reader with NT_VC_DEBLOCK=0: otherwise it looks into the next rows too until it knows volcomp's q).
A program that was stopped begins its unfinished files anew. gate(k) is called before anything of file k is asked for (adapt.py puts the refusal of files that come to the bar there).
end (0: none): of a file that reaches across slice end only the rows of chunks that end at or below it are asked for; the others stand as missing in the index kept here, so they read as nothing, and such a file is not the server's bytes. A file wholly above it is not asked for at all"""
import collections, http.client, itertools, json, os, queue, shutil, struct, threading, time, urllib.parse, numpy as np
STEP = 4 << 20; NONE = 2 ** 64 - 1
def crc32c(b):
    T = []; c = 0xFFFFFFFF
    for i in range(256):
        for _ in range(8): i = i >> 1 ^ 0x82F63B78 * (i & 1)
        T.append(i)
    for v in b: c = T[(c ^ v) & 255] ^ c >> 8
    return c ^ 0xFFFFFFFF
class Scan:
    def __init__(s, url, d, side, n, gate, fail, end=0):
        s.url, s.d, s.now, s.side, s.n, s.gate, s.fail, s.end = url, d, d + "now/", side, n, gate, fail, end; s.cv = threading.Condition(); s.jobs = queue.PriorityQueue(); s.no = itertools.count(); s.way = {}; s.loc = threading.local(); s.got = 0; s.row = None; s.first = threading.Lock()
    def ask(s, name, lo=None, hi=0):   # bytes lo .. hi - 1 of a file (lo < 0: its last -lo; None: all) and its length, over the thread's own open connection; None: no such file
        u = urllib.parse.urlsplit(s.url + name); h = {"User-Agent": "wsm-bench"}
        if lo is not None: h["Range"] = f"bytes={lo}" if lo < 0 else f"bytes={lo}-{hi - 1}"
        for i in range(30):
            try:
                if getattr(s.loc, "c", None) and time.time() - s.loc.t > 15: s.loc.c = s.loc.c.close()   # the server may have closed it meanwhile
                if not getattr(s.loc, "c", None): s.loc.c = (http.client.HTTPConnection if u.scheme == "http" else http.client.HTTPSConnection)(u.netloc, timeout=60)
                s.loc.c.request("GET", u.path, headers=h); r = s.loc.c.getresponse(); s.loc.t = time.time()
                if r.status in (403, 404): r.read(); return None
                if r.status == (200 if lo is None else 206):
                    b = r.read(); n = len(b) if lo is None else int(r.headers["Content-Range"].split("/")[1])
                    if len(b) == (n if lo is None else min(-lo, n) if lo < 0 else hi - lo): return b, n
            except (OSError, http.client.HTTPException, ValueError, TypeError): pass
            c, s.loc.c = getattr(s.loc, "c", None), None; c and c.close(); time.sleep(min(60, 3 * (i + 1)))
        s.fail(f"scan {name} {lo}: not fetched")
    def begin(s):   # the scan's description, once; the threads
        with s.first:
            if s.row: return
            shutil.rmtree(s.now, True); os.makedirs(s.now); p = s.d + "zarr.json"
            if not os.path.exists(p): open(p + ".part", "wb").write(s.ask("zarr.json")[0]); os.replace(p + ".part", p)
            os.link(p, s.now + "zarr.json"); j = json.load(open(p)); c = j["codecs"][0]["configuration"]; assert j["chunk_grid"]["configuration"]["chunk_shape"] == [s.side] * 3 and c["index_location"] == "end", "not a scan in files of this size"
            assert all(v["name"] != "volcomp" or v["configuration"]["q"] < 8 for v in c["codecs"]), "volcomp from q 8 on is smoothed over the chunks' faces when it is read (nwc's lib/data.c): its rows cannot be read one by one"
            s.m = s.side // c["chunk_shape"][0]; s.ix = 16 * s.m ** 3 + 4 * any(q["name"] == "crc32c" for q in c["index_codecs"]); s.row = c["chunk_shape"][0]
            for _ in range(s.n): threading.Thread(target=s.work, daemon=True).start()
    def name(s, k): return "c/%d/%d/%d" % k
    def whole(s, k):
        p = s.name(k)
        if s.end and k[0] * s.side >= s.end or os.path.exists(s.d + p + ".no"): return True
        if not os.path.exists(s.d + p): return False
        with s.first:   # (from an earlier run)
            if not os.path.exists(s.now + p): os.makedirs(os.path.dirname(s.now + p), exist_ok=True); os.link(s.d + p, s.now + p)
        return True
    def open(s, k):   # a file's index -> its .part with the index in place, and its pieces: [(from, to, the rows with bytes in it)]
        p = s.name(k); q = s.ask(p, -s.ix); [os.makedirs(os.path.dirname(d + p), exist_ok=True) for d in (s.d, s.now)]
        if q is None: return None
        b, n = q; end = n - s.ix; m = s.m; I = np.frombuffer(b[:16 * m ** 3], "<u8").reshape(m, -1, 2) if end >= 0 else s.fail(f"scan {p}: shorter than its index")
        cut = s.end and (k[0] + 1) * s.side > s.end
        if cut: I = I.copy(); I[(s.end - k[0] * s.side) // s.row:] = NONE; x = I.tobytes(); b = x + (struct.pack("<I", crc32c(x)) if s.ix > len(x) else b"")
        R = [(r, int(v[:, 0].min()), int(v.sum(1).max())) for r in range(m) for v in [I[r][I[r, :, 0] != NONE]] if len(v)]
        if any(v[2] > end for v in R): s.fail(f"scan {p}: its index names bytes behind its end")
        if cut and any(a[2] > c[1] for a, c in zip(R, R[1:])): s.fail(f"scan {p}: rows not in order, so those above slice {s.end} cannot be left out")
        fin = max([v[2] for v in R], default=0) if cut else end
        S = [(R[i][1] if i else 0, R[i + 1][1] if i + 1 < len(R) else fin, (R[i][0],)) for i in range(len(R))] if all(a[2] <= c[1] for a, c in zip(R, R[1:])) else [(0, fin, tuple(range(m)))]; O = []   # chunks lie row after row; if not, every row waits for all bytes
        for a, c, rs in S or [(0, fin, ())]:
            if O and c - O[-1][0] <= STEP: O[-1] = (O[-1][0], c, O[-1][2] + rs)   # small rows in one piece
            else: g = -(-(c - a) // STEP); O += [(a + (c - a) * i // g, a + (c - a) * (i + 1) // g, rs) for i in range(g)]
        for f in (s.d + p + ".part", s.now + p): os.path.exists(f) and os.remove(f)
        f = open(s.d + p + ".part", "w+b"); f.truncate(n); os.pwrite(f.fileno(), b, end); os.link(s.d + p + ".part", s.now + p); return O, f
    def work(s):
        try:
            while True:
                _, _, k, w, i = s.jobs.get()
                with s.cv:
                    if s.way.get(k) is not w or i not in w["todo"]: continue   # fetched for a more urgent call, or dropped
                    w["todo"].remove(i)
                if i < 0: q = s.open(k); lo = hi = 0; rs = ()
                else: lo, hi, rs = w["p"][i]; os.pwrite(w["f"].fileno(), s.ask(s.name(k), lo, hi)[0], lo)
                with s.cv:
                    s.got += hi - lo
                    if s.way.get(k) is not w: continue   # dropped meanwhile; its file closes with w
                    if i >= 0: w["left"].subtract(rs); w["n"] -= 1
                    elif q: w.update(p=q[0], f=q[1], todo=set(range(len(q[0]))), n=len(q[0]), left=collections.Counter(r for v in q[0] for r in v[2]))
                    else: open(s.d + s.name(k) + ".no", "w").close(); w["n"] = 0
                    if not w["n"]:
                        if "f" in w: os.replace(s.d + s.name(k) + ".part", s.d + s.name(k))
                        del s.way[k]
                    s.cv.notify_all()
        except BaseException as e: s.fail(f"scan: {e!r}")
    def need(s, K, p=0, go=lambda: True):   # False: go() said no, and what was begun comes by itself
        s.begin(); put = {}
        with s.cv:
            while True:
                M = [(k, r) for k, r in K if not s.whole(k) and not ("p" in s.way.get(k, ()) and not any(s.way[k]["left"][v] for v in r))]
                if not M: return True
                if not go(): return False
                for k, r in M:
                    if k not in s.way: s.gate(k); s.way[k] = {"todo": {-1}, "n": 1}
                    w = s.way[k]; at = (w, "p" in w)
                    if k in put and put[k][0] is w and put[k][1] == at[1]: continue
                    put[k] = at
                    for i in sorted(w["todo"]): s.jobs.put((p if i < 0 or set(w["p"][i][2]) & set(r) else max(p, 1) + .5, next(s.no), k, w, i))
                s.cv.wait(5)
    def drop(s, z):   # the files of one z, whole or under way
        with s.cv:
            for k in [k for k in s.way if k[0] == z]: del s.way[k]
            for d in (s.d, s.now): shutil.rmtree(f"{d}c/{z}", True)
