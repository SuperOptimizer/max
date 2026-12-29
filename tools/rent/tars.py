"""tars.py: folders of many small files (zarr chunks: labels, maps) as a few large tars in the store, of which a machine reads only the files it needs. No keys, Python alone.
    tars.py pack BASE OUT NAME FOLDER ..      folders below BASE into OUT/NAME-00.tar, -01 .. (up to --gb 4 each, not packed again), each with its list beside it, NAME-00.idx.gz: every file's place, length and crc32. FOLDER may be @LIST: only the files the list names (a path a line, below BASE or relative to it; one that is not there is counted). Neighbours in space (names that end in z.y.x or z/y/x) lie side by side
    tars.py index TAR|- OUT.idx.gz            the list for a tar that is there already (one from outside, too: curl URL | tars.py index - OUT.idx.gz)
    tars.py get LINKS.json NEED.txt ROOT      the files named in NEED.txt (a path a line; below ROOT, or as they are called in the tars) into ROOT; what is there in full stays. Files a gap (--gap 256 KB) or less apart come in one request, --jobs 32 at once.
                                              A file that no list knows is counted, and no fault: an empty zarr chunk is not stored (--all: then it ends with 1)
LINKS.json: {path or address: address}, or what `spot.py links PREFIX` prints; X.idx.gz and X.tar belong together. On our machines $LINKS is such a file for the job's "read" folders, and is made new every 25 minutes (the store's links live an hour)"""
import gzip, io, json, os, sys, tarfile, threading, time, urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
def place(f):   # the order in a tar: the folder, then along a curve that keeps neighbours in space together
    d, n = os.path.split(f); q = n.split("."); q = q if len(q) == 3 else f.split("/")[-3:]
    if not all(v.isdigit() for v in q): return (d, 0, 0, n)
    k = 0
    for b in range(20):
        for i, v in enumerate(reversed(q)): k |= (int(v) >> b & 1) << 3 * b + i
    return (d if q[0] in n else "/".join(f.split("/")[:-3]), 1, k, n)
def pack(base, out, name, *D, gb=4.):
    B = base.replace("\\", "/").rstrip("/") + "/"; F = set(); no = 0
    for d in D:
        if d[0] == "@":
            for l in open(d[1:], encoding="utf8"):
                n = l.strip().replace("\\", "/").removeprefix(B)
                if n: assert n[0] != "/" and ".." not in n.split("/"), f"not below {B}: {n}"; there = os.path.isfile(B + n); no += not there; there and F.add(n)
        else: F |= {os.path.join(a, f).replace("\\", "/")[len(B):] for a, _, L in os.walk(B + d.strip("/")) for f in L}
    F = sorted(F, key=place); i = 0; k = 0; os.makedirs(out, exist_ok=True); print(f"{len(F)} files; {no} of the lists are not there", flush=True)
    while i < len(F):
        o = f"{out}/{name}-{k:02d}"; at = 0; I = []
        with open(o + ".tar.part", "wb") as g:
            while i < len(F) and (at < gb * 1e9 or not I):
                b = open(os.path.join(base, F[i]), "rb").read(); h = tarfile.TarInfo(F[i]); h.size = len(b); h = h.tobuf(tarfile.GNU_FORMAT); g.write(h); g.write(b); g.write(bytes(-len(b) % 512)); I.append((F[i], at + len(h), len(b), zlib.crc32(b))); at += len(h) + len(b) + -len(b) % 512; i += 1
            g.write(bytes(1024))
        lists(I, o + ".idx.gz"); os.replace(o + ".tar.part", o + ".tar"); k += 1; print(f"{o}.tar {len(I)} files {at / 1e9:.2f} GB", flush=True)
def lists(I, f):   # a line a file; the folder only where it changes
    d = None; o = io.StringIO()
    for n, a, l, c in I:
        e, _, b = n.rpartition("/")
        if e != d: d = e; o.write(f"/{d}\n")
        o.write(f"{b}\t{a}\t{l}\t{c:08x}\n")
    with open(f + ".part", "wb") as g: g.write(gzip.compress(o.getvalue().encode(), 6, mtime=0))
    os.replace(f + ".part", f)
def index(src, f):
    I = []
    with (tarfile.open(fileobj=sys.stdin.buffer, mode="r|") if src == "-" else tarfile.open(src, "r:")) as t:
        for m in t:
            if m.isfile():
                c = 0; r = t.extractfile(m)
                while b := r.read(1 << 22): c = zlib.crc32(b, c)
                I.append((m.name.removeprefix("./"), m.offset_data, m.size, c))
    lists(I, f); print(f"{len(I)} files, {sum(i[2] for i in I) / 1e9:.2f} GB")
def get(links, need, root, gap=256 << 10, jobs=32, most=32 << 20):
    def table(): J = json.load(open(links, encoding="utf8")); return J if isinstance(J, dict) else {f["path"]: f["url"] for f in J}
    for _ in range(120):   # (on a machine that has just begun they are on their way)
        if os.path.exists(links): break
        time.sleep(5)
    L = [table()]; mu = threading.Lock(); t0 = time.time(); root = root.replace("\\", "/").rstrip("/"); W = {}; lost = []; B = [0, 0, 0]
    def ask(p, a=None, b=None):
        for t in range(12):
            u = L[0][p]
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python", **({"Range": f"bytes={a}-{b - 1}"} if b else {})}), timeout=60) as r:
                    d = r.read()
                    if b and r.status != 206: raise SystemExit(f"{p}: its server does not give parts of a file")
                if not b or len(d) == b - a: return d
            except urllib.error.HTTPError as e:   # (401, 403, 410: the link has run out; a new list of links comes)
                if e.code not in (401, 403, 408, 410, 429) and e.code < 500: raise OSError(f"{p}: {e.code}") from None
            except OSError: pass
            time.sleep(min(60, 1 + 3 * t))
            with mu:
                try: L[0] = {**L[0], **table()}
                except (OSError, ValueError): pass
        raise OSError("cannot read " + p)
    for l in open(need, encoding="utf8"):
        n = l.strip().replace("\\", "/"); n = n[len(root) + 1:] if n.startswith(root + "/") else n
        if n: assert ".." not in n.split("/") and n[0] != "/", n; W[n] = None
    P = [p for p in L[0] if p.endswith(".idx.gz") and p[:-7] + ".tar" in L[0]]; n = len(W)
    def read(p):
        d = ""; o = []
        for again in range(4):
            try: T = gzip.decompress(ask(p)).decode().split("\n"); break   # (with its own check sum)
            except (OSError, EOFError, zlib.error):
                if again == 3: raise
        for l in T:
            if l[:1] == "/": d = l[1:] + "/" if l[1:] else ""
            elif l:
                b, a, s, c = l.split("\t"); b = d + b
                if b in W: o.append((b, p[:-7] + ".tar", int(a), int(s), int(c, 16)))
        return o
    with ThreadPoolExecutor(jobs) as E:
        for o in E.map(read, sorted(P)):
            for b, *x in o: W[b] = x   # (of two the later list counts)
        no = [b for b, x in W.items() if x is None]; X = sorted((*x, b) for b, x in W.items() if x and not (os.path.exists(f"{root}/{b}") and os.path.getsize(f"{root}/{b}") == x[2])); R = []
        for t, a, s, c, b in X:
            if R and R[-1][0] == t and a - R[-1][2] <= gap and a + s - R[-1][1] <= most: R[-1][2] = a + s; R[-1][3].append((a, s, c, b))
            else: R.append([t, a, a + s, [(a, s, c, b)]])
        for d in {os.path.dirname(f"{root}/{x[4]}") for x in X}: os.makedirs(d, exist_ok=True)
        def one(r):
            t, a, e, F = r
            for again in range(3):
                q = ask(t, a, e) if e > a else b""; bad = [b for o, s, c, b in F if zlib.crc32(q[o - a:o - a + s]) != c]
                if not bad: break
            else: raise OSError(f"{t}: {bad[0]} does not come whole")
            for o, s, c, b in F:
                f = f"{root}/{b}"
                with open(f + ".part", "wb") as g: g.write(q[o - a:o - a + s])
                os.replace(f + ".part", f)
            with mu: B[0] += e - a; B[1] += sum(x[1] for x in F); B[2] += len(F)
        list(E.map(one, R))
    print(f"{n} files wanted: {B[2]} fetched in {len(R)} requests, {B[1] / 1e9:.2f} GB ({B[0] / 1e9:.2f} with the gaps), {n - len(no) - B[2]} were there, {len(no)} in no list{', e.g. ' + no[0] if no else ''}; {time.time() - t0:.1f} s", flush=True); return no
def main(a):
    o = {}
    for k, f in (("--gb", float), ("--gap", lambda v: int(float(v) * 1024)), ("--jobs", int)):
        if k in a: i = a.index(k); o[k[2:]] = f(a[i + 1]); del a[i:i + 2]
    every = "--all" in a and not a.remove("--all"); c = a[0] if a else ""
    if c == "pack" and len(a) > 4: pack(*a[1:], **o)
    elif c == "index" and len(a) == 3: index(*a[1:])
    elif c == "get" and len(a) == 4: sys.exit(1 if get(*a[1:], **o) and every else 0)
    else: sys.exit(__doc__)
if __name__ == "__main__": main(sys.argv[1:])
