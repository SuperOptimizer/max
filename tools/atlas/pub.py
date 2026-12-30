"""pub.py DIR SCROLL/segments/NAME[/..] | SCROLL/representations/predictions/{ink,ink-3d,windings}/NAME[/..] | SCROLL/volumes/NAME.zarr [-n 8] [--grow README.md,files.tsv] [--read | --readall] < LOGIN: every file of DIR to our community folder (dl.ash2txt.org/community-uploads/forrest/volcomp/..), over SFTP, a process each.
The login comes on stdin and stays in memory (over ssh from the laptop: never a file, an argument or a log on a rented machine; never to a machine whose host is not verified). The server's key is pinned. A file goes up as NAME.part and gets its name when its size is right.
Nothing there is deleted or written over: a name that is there with the same size is passed over, with another size it stops everything. Only the names of --grow, at the top of DIR, may replace what is there (README, tables).
Names that begin with a dot or end in .t, .tmp, .part stay here. Text files that hold a path of ours, a machine's address or a key stop the run before anything goes up. --read: each file that went up is fetched back over HTTPS and must have the same sha256; --readall: also the files that were there already; --side b: for a second run into the same folder at the same time, whose half-sent files then have names of their own (NAME.b.part): two runs that write one .part spoil it.
Needs paramiko (pip install --target DIR paramiko, PYTHONPATH=DIR)"""
import base64, hashlib, http.client, io, multiprocessing as mp, os, posixpath, re, stat, sys, threading, time, urllib.parse, urllib.request
sys.dont_write_bytecode = True
PIN = "Lrs1tuMjNjDVWJSIPX3zTeXvGIKQyviNu3nePxMmXx0"; TOP = "/volcomp/"; WEB = "https://dl.ash2txt.org/community-uploads/forrest"; LOGIN = ""; SIDE = ""; C = None; MADE = set(); LOCK = threading.RLock(); MINE = threading.local()
OK = re.compile(r"[A-Za-z0-9]+/(segments|representations/predictions/(ink(-3d)?|windings))/[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9._-]+)*|[A-Za-z0-9]+/volumes/[A-Za-z0-9][A-Za-z0-9._-]*\.zarr"); TEXT = (".md", ".txt", ".csv", ".tsv", ".json", ".html", ".log", ".py")
BAD = re.compile(rb"/root/|[A-Za-z]:[\\/]+Users|/home/\w|\bhf_\w{8}|ssh\d*\.vast|root@|BEGIN [A-Z ]*PRIVATE|X-Amz-Signature")
try: sys.path.append(os.path.expanduser("~/max-wt/spot/tools/rent")); import wire   # (at home: one limit for all programs on the line; a rented machine has none)
except ImportError: wire = None
def con():
    """this thread's own channel on the process's one connection"""
    global C
    with LOCK: return line()
def line():
    global C
    import paramiko
    if C is None:
        c = {m[1].lower(): m[2].strip() for m in re.finditer(r"(?m)^\s*(host|port|user|pass)\w*\s*[:=]\s*(.+)$", LOGIN, re.I)}; t = paramiko.Transport((c["host"], int(c["port"])), default_window_size=2**26, default_max_packet_size=2**15); t.get_security_options().key_types = ("rsa-sha2-512", "rsa-sha2-256"); t.start_client(timeout=40)
        if base64.b64encode(hashlib.sha256(t.get_remote_server_key().asbytes()).digest()).decode().rstrip("=") != PIN: t.close(); raise SystemExit("the server's key is not the pinned one")
        t.auth_password(c["user"], c["pass"]); t.set_keepalive(20); C = (t, {})
    k = threading.get_ident()
    if k not in C[1]: C[1][k] = paramiko.SFTPClient.from_transport(C[0])
    return C[1][k]
def drop():
    global C
    with LOCK:
        try: C and C[0].close()
        except Exception: pass
        C = None
def size(p):
    try: return con().stat(p).st_size
    except FileNotFoundError: return None
def mkdirs(d):
    for i in range(1, d.count("/") + 1):
        q = "/".join(d.split("/")[:i + 1])
        if q in MADE: continue   # (a zarr has hundreds of folders: ten questions each took ten minutes)
        MADE.add(q)
        try: con().stat(q)
        except FileNotFoundError:
            try: con().mkdir(q)
            except IOError: con().stat(q)
def put(f, p, grow):
    private(p)
    """file f to path p: 'there', 'up' or 'new' (replaced)"""
    n = os.path.getsize(f); part = p + SIDE + ".part"
    for t in range(6):
        try:
            h = size(p)
            if h is not None and not grow:
                if h == n:
                    if t and SIDE:   # the other run was first: our own half-sent file goes
                        try: con().remove(part)
                        except IOError: pass
                    return "there"
                raise SystemExit(f"{p} is there with {h} bytes, ours has {n}: not touched")
            with open(f, "rb") as a, con().open(part, "wb") as b:
                b.set_pipelined(True)
                while d := a.read(1 << 18): wire and wire.take(len(d), "up"); b.write(d)
            if size(part) != n: raise IOError("short upload")
            (con().posix_rename if grow else con().rename)(part, p)
            if size(p) != n: raise IOError("not right after its renaming")
            return "up" if h is None else "new"
        except SystemExit: raise
        except Exception:
            drop()
            if t == 5: raise
            time.sleep(5 * 2**t)
def same(f, p):
    h, g = hashlib.sha256(), hashlib.sha256()
    with open(f, "rb") as a:
        while d := a.read(1 << 20): h.update(d)
    for t in range(4):
        try:
            g = hashlib.sha256(); m = 0; u = urllib.parse.urlsplit(WEB + urllib.parse.quote(p) + "?t=%d" % time.time())
            if not getattr(MINE, "web", None): MINE.web = http.client.HTTPSConnection(u.netloc, timeout=60)   # (kept open from file to file: a new one for each costs three journeys to the server and back)
            MINE.web.request("GET", u.path + "?" + u.query, headers={"User-Agent": "python"})
            with MINE.web.getresponse() as r:
                if r.status != 200: raise OSError(f"answer {r.status}")
                while d := r.read(1 << 18): wire and wire.take(len(d)); g.update(d); m += len(d)
                if m < int(r.headers.get("Content-Length") or 0): raise OSError("the line broke")   # read() ends there without a word
            return h.digest() == g.digest()
        except Exception:
            if getattr(MINE, "web", None): MINE.web.close()
            MINE.web = None; time.sleep(5 * 2**t if t else 1)
    return None
PRIVATE = r"(?!)"   # names of which nothing may go up; none since 28 December 2026
def private(p):
    if re.search(PRIVATE, p): raise SystemExit("this scroll's ink, unwraps, votes and maps are listed as private here: nothing went up")
def init(l, side=""): global LOGIN, SIDE; LOGIN, SIDE = l, side
def one(j):
    f, p, grow, read = j; t = time.time()
    try: r = put(f, p, grow)
    except SystemExit as e: return p, 0, "STOP " + str(e), 0
    except Exception as e: return p, 0, f"FAILED {type(e).__name__}", 0
    if read and (r != "there" or read > 1) and (q := same(f, p)) is not True: r = "COULD NOT BE read back" if q is None else "NOT THE SAME read back"
    return p, os.path.getsize(f), r, time.time() - t
def main():
    a = sys.argv[1:]; read = 2 if "--readall" in a else int("--read" in a); opt = lambda k, d: a[a.index(k) + 1] if k in a else d; S, D = a[0], a[1].strip("/"); G = [g for g in opt("--grow", "").split(",") if g]; N = int(opt("-n", "8")); side = opt("--side", ""); assert re.fullmatch(r"[a-z0-9]{0,8}", side); side = side and "." + side
    if any(f[0] == "." and f[1:] in ("zarray", "zattrs", "zgroup", "zmetadata") for _, _, l in os.walk(S) for f in l): raise SystemExit("a zarr of version 2: its .zarray files would stay behind (names that begin with a dot)")
    if not OK.fullmatch(D) or posixpath.normpath(D) != D or ".." in D: raise SystemExit("not a folder of the scheme: " + D)
    L = sorted(os.path.relpath(os.path.join(d, f), S).replace(os.sep, "/") for d, _, l in os.walk(S) for f in l if f[0] != "." and not f.endswith((".t", ".tmp", ".part"))); assert L, "nothing there"
    R = any("-RESERVED-" in f for f in L); W = "/segments/" in D or "/windings/" in D   # (an unwrap's or the votes' files do not say it in their names, only the folder does)
    T = all(f in G for f in L)   # (READMEs and tables alone: their names cannot say it, and into such a folder they may go)
    if R and "-RESERVED" not in D or not W and not T and (R or D.endswith("-RESERVED.zarr")) != ("-RESERVED" in D): raise SystemExit("a part held back for the Grand Prize goes to a folder called ..-RESERVED, and nothing else does")
    for f in L:
        if f.endswith(TEXT) and (m := BAD.search(open(f"{S}/{f}", "rb").read())): raise SystemExit(f"{f} holds {m[0][:12]!r}..: nothing went up")
    private(D)
    login = sys.stdin.read(); init(login); T = TOP + D; [mkdirs(d) for d in sorted({(T + "/" + f).rsplit("/", 1)[0] for f in L})]; drop(); b = 0; bad = 0; n = 0; t0 = time.time()
    # never fork: the connection's thread may hold a lock just then, and a worker that inherits it waits for ever (12 of 16 did)
    with mp.get_context("spawn").Pool(min(N, len(L)), init, (login, side)) as pool:
        for p, s, r, t in pool.imap_unordered(one, [(f"{S}/{f}", f"{T}/{f}", f in G, read) for f in L]):
            if r in ("up", "new"): b += s; n += 1
            elif r != "there": bad += 1
            print(f"{time.strftime('%T', time.gmtime())} {r} {p[len(TOP):]} {s} {t:.0f} s; {b / 1e6 / (time.time() - t0):.1f} MB/s in all", flush=True)
    print("PUBLISHED" if not bad else "NOT WHOLE", n, "of", len(L), "files,", b, "bytes,", bad, "faults, %.0f s" % (time.time() - t0), WEB + T + "/", flush=True); sys.exit(bad > 0)
if __name__ == "__main__": main()
