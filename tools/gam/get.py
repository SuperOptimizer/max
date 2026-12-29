"""get.py: parts of a sharded scan (zarr v3 over HTTP, e.g. the bucket's packed copies) on the local disk, for programs that read whole files: every shard is a file of its full length with its index, only the asked chunks' bytes
are in it (the rest are holes). As a program: get.py URL DIR Z Y X D H W fetches a box; the zarr's own zarr.json comes along.
Scan(url, dir, n).box(o, d): the chunks that a box of voxels touches, by at most n requests at once; returns the bytes fetched. have(o, d): which chunks of the box exist (the shards' indexes say it), as a dict of positions."""
import http.client, json, os, queue, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
GAP, STEP = 128 << 10, 8 << 20
class Scan:
    def __init__(s, url, d, n=48):
        s.u = urllib.parse.urlsplit(url.rstrip("/") + "/"); s.d = d.rstrip("/") + "/"; s.loc = threading.local(); s.E = ThreadPoolExecutor(n); s.I = {}; s.mu = threading.Lock(); os.makedirs(s.d, exist_ok=True)
        b = s.ask("zarr.json")[0]; J = json.loads(b); open(s.d + "zarr.json", "wb").write(b); c = J["codecs"][0]["configuration"]; s.shape = J["shape"]; s.side = J["chunk_grid"]["configuration"]["chunk_shape"][0]; s.c = c["chunk_shape"][0]; assert c["index_location"] == "end"; s.k = s.side // s.c
    def ask(s, name, lo=None, hi=0):
        """bytes lo .. hi - 1 of a file (lo < 0: its last -lo; None: all) and its length; None: there is no such file"""
        h = {"User-Agent": "python"}
        if lo is not None: h["Range"] = f"bytes={lo}" if lo < 0 else f"bytes={lo}-{hi - 1}"
        for i in range(12):
            try:
                if getattr(s.loc, "c", None) and time.time() - s.loc.t > 15: s.loc.c.close(); s.loc.c = None
                if not getattr(s.loc, "c", None): s.loc.c = (http.client.HTTPSConnection if s.u.scheme == "https" else http.client.HTTPConnection)(s.u.netloc, timeout=40)
                s.loc.c.request("GET", s.u.path + name, headers=h); r = s.loc.c.getresponse(); b = r.read(); s.loc.t = time.time()
                if r.status in (403, 404): return None
                if r.status == (200 if lo is None else 206):
                    n = len(b) if lo is None else int(r.headers["Content-Range"].split("/")[1])
                    if len(b) == (n if lo is None else min(-lo, n) if lo < 0 else hi - lo): return b, n
            except (OSError, http.client.HTTPException, ValueError, TypeError): pass
            c, s.loc.c = getattr(s.loc, "c", None), None; c and c.close(); time.sleep(min(30, 1.5 ** i))
        raise OSError(f"not fetched: {name} {lo}")
    def index(s, k):
        """a shard's index [k, k, k, 2] (offset, length; -1: no such chunk), None if there is no such shard; its file is made"""
        with s.mu: L = s.I.setdefault(k, [threading.Lock(), None, False])
        with L[0]:
            if not L[2]:
                n = s.k ** 3 * 16 + 4; a = s.ask("c/%d/%d/%d" % k, -n)
                if a:
                    f = s.d + "c/%d/%d/%d" % k; os.makedirs(os.path.dirname(f), exist_ok=True); L[1] = np.frombuffer(a[0][:-4], "<i8").reshape(s.k, s.k, s.k, 2)
                    with open(f, "wb") as g: g.truncate(a[1]); g.seek(a[1] - n); g.write(a[0])
                L[2] = True
            return L[1]
    def cells(s, o, d):
        """per shard that the box touches: its number, the box's chunks in it (from, to)"""
        lo = [max(0, v) // s.c for v in o]; hi = [-(-min(v + w, n) // s.c) for v, w, n in zip(o, d, s.shape)]
        if any(a >= b for a, b in zip(lo, hi)): return []
        R = [[(q, max(a - q * s.k, 0), min(b - q * s.k, s.k)) for q in range(a // s.k, (b - 1) // s.k + 1)] for a, b in zip(lo, hi)]
        return [((z[0], y[0], x[0]), (z[1:], y[1:], x[1:])) for z in R[0] for y in R[1] for x in R[2]]
    def have(s, o, d):
        L = s.cells(o, d); return {k: (I[a[0]:a[1], b[0]:b[1], c[0]:c[1], 0] >= 0, (a[0], b[0], c[0])) for (k, (a, b, c)), I in zip(L, s.E.map(lambda q: s.index(q[0]), L)) if I is not None}
    def box(s, o, d):
        L = s.cells(o, d); J = []
        for (k, (a, b, c)), I in zip(L, list(s.E.map(lambda q: s.index(q[0]), L))):
            if I is None: continue
            q = I[a[0]:a[1], b[0]:b[1], c[0]:c[1]].reshape(-1, 2); q = q[q[:, 0] >= 0]; q = q[np.argsort(q[:, 0])]; r = []
            for f, n in q.tolist():
                if r and f - r[-1][1] <= GAP: r[-1][1] = max(r[-1][1], f + n)
                else: r.append([f, f + n])
            J += [(k, v, min(v + STEP, w)) for f, w in r for v in range(f, w, STEP)]
        def one(j):
            k, lo, hi = j; b = s.ask("c/%d/%d/%d" % k, lo, hi)[0]
            with open(s.d + "c/%d/%d/%d" % k, "r+b") as g: g.seek(lo); g.write(b)
            return len(b)
        return sum(s.E.map(one, J))
    def drop(s):   # all files so far
        import shutil
        shutil.rmtree(s.d + "c", True); s.I = {}
if __name__ == "__main__":
    a = [int(v) for v in sys.argv[3:9]]; t = time.time(); S = Scan(sys.argv[1], sys.argv[2]); n = S.box(a[:3], a[3:]); t = time.time() - t; print("%.1f MB in %.1f s, %.0f MB/s" % (n / 1e6, t, n / 1e6 / t))
