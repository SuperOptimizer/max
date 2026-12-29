"""names.py WORDS [--settings NAME] [--texts OUT.tgz] FILE.. | - < URLS | --clean OUT FILE: what in a package tells whose it is: names, homes, mail addresses, keys. Nothing goes to a rented machine before this has passed it (spot.py look, put).
Looks at the files' names, the tar's owner fields and every byte (of numpy's arrays of numbers the first MB), also inside tar, zip, gz and zst that lie in one another; unpacks nothing onto the disk. WORDS (not in the repo, or the check would publish them): lines
"kind <tab> word <tab> what may stand right before it (then it is allowed)"; "key <tab> ~/file": the long words of that file, never printed. URLS: lines "name <tab> url". A line per fault; code 1 if there was one.
--texts: for a big package on a rented machine, where WORDS is /dev/null: all names in it, its texts under 1 MB (200 MB in all) and of the others the different words (every number a 0), to be looked at at home with our words. --settings: the one file in it that may name the private store. --clean: writes the tar OUT (.tar, .tgz, .tar.zst) anew without owners, CLAUDE.md, .git and Python's leavings, "~" for our home folder in texts (x's of the same length in programs); a key stays and is refused"""
import http.client, io, os, re, shutil, sys, tarfile, tempfile, time, urllib.request, zipfile
HOME = re.compile(rb"(?i)(?:(?<![\w.}$*)-])/home/|(?:(?<![\w.}$*)-])|\b[a-z]:|/[a-z])[/\\]+Users[/\\]+)([a-z0-9][\w.-]*)"); FREE = {b"runner", b"runneradmin", b"conda", b"vsts", b"builder", b"user", b"myuser", b"u", b"root"}   # (the build machines of public libraries)
MAIL = re.compile(rb"(?<![\w.%+-])[A-Za-z0-9][\w.%+-]{0,63}@(?:[A-Za-z0-9-]+\.)+(?:com|org|net|edu|gov|io|dev|me|ai|de|uk)\b"); MFREE = re.compile(rb"(?i)no-?reply|^git@github|@example\.|@ssh\d*\.vast\.ai")
KEY = re.compile(rb"(?<![\w+/-])(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{20,}|rpa_[A-Z0-9]{30,}|sk-ant-[\w-]{20,}|AKIA[0-9A-Z]{16})|BEGIN [A-Z ]*PRIVATE KEY-----\s+[\w+/]{40}|X-Amz-Signature=[0-9a-f]{20,}|ssh-(?:rsa|ed25519) AAAA[\w+/]{20,}")
DATA = re.compile(r"\.([ui]8|[ui]16|f16|f32|raw|npy|npz|bin|c)$|/[\d/]+$")   # numbers: of five letters in a row there are some by chance
CUBE = re.compile(r"\.zarr/(?:[\w-]+/)*\d+(?:[./]\d+)*$")   # a cube of a volume: numbers also where the first of them hold no 0. In 140 GB of a scan "hf_" and thirty letters stood seven times by chance; our own keys, as they are, are looked for there too
KEYS = (b"hf_", b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_", b"github_pat_", b"rpa_", b"sk-ant-", b"akia", b"private key", b"x-amz-signature=", b"ssh-rsa", b"ssh-ed25519")
# what is private although it names nobody (notes on one papyrus' ink once went out so): a file that says of itself that it stays here, our docs (nwc's are public, and libraries bring their own), ink/private, and in tables the words that tell which columns of a papyrus are meant
PRIV = re.compile(rb"(?i)(?:leaves?|stays? in|remains? in) th(?:is|e) re" rb"po\b"); DOCS = re.compile(r"(?:^|/)(docs|ink/private)(?:/|$)"); OPEN = re.compile(r"(^|/)nwc\w{0,2}/docs(/|$)"); TABLE = re.compile(r"\.tsv$"); PLACE = re.compile(rb"(?i)\bcolumns? \d[\d,]*(?: and \d+)?\b[^\t\n]{0,40}\bstrip|\bmap (?:columns|rows) \d|\bcm from the core"); HELD = re.compile(r"(^|/)heldout-ink[^/]*\.tsv$")
def told(l): q = l.rstrip(b"\r\n").split(b"\t"); return len(q) > 11 and l[:1] != b"#" and q[0] != b"not_for" and q[-1].strip() not in (b"", b"-")   # a row of the held-out table whose last column says what lies there
PRINT = bytes(range(32, 127)) + b"\t\r\n"
ABC = bytes(range(65, 91)) + bytes(range(97, 123))
LIBS = re.compile(r"(site|dist)-packages/|(^|/)(usr|ext|include|lib|lib64|v/bin)/")
def near(b, l, lits, rx, back=70, on=300):   # matches of rx round the places where one of the plain words stands: looking for the words first is fifty times faster
    D = set()
    for w in lits:
        i = l.find(w)
        while i >= 0:
            for m in rx.finditer(b, max(0, i - back), i + on):
                if m.start() <= i < m.end() and m.span() not in D: D.add(m.span()); yield m
            i = l.find(w, i + len(w))
def unzst(f):   # what a zst stream holds; without Python's library the machine's own program does it
    try: import zstandard; return zstandard.ZstdDecompressor(max_window_size=1 << 31).stream_reader(f, read_across_frames=True)
    except ImportError: import subprocess, threading
    p = subprocess.Popen(["zstd", "-dc", "--long=31"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def feed():
        try: shutil.copyfileobj(f, p.stdin, 1 << 20)
        except BrokenPipeError: pass
        p.stdin.close()
    threading.Thread(target=feed, daemon=True).start(); return p.stdout
def words(f):
    W = []
    for l in open(f, encoding="utf8"):
        q = l.rstrip("\n").split("\t")
        if q[0] == "key": W += [("key of " + os.path.basename(q[1]), w.lower().encode(), b"") for w in re.split(r"[\s:=]+", open(os.path.expanduser(q[1])).read()) if len(w) >= 20]
        elif len(q) > 1 and q[1]: W.append((q[0], q[1].lower().encode(), (q[2] if len(q) > 2 else "").lower().encode()))
    return W
class Look:
    def __init__(s, W): s.W, s.F, s.n = W, {}, 0; s.settings = ""; s.T = None; s.nt = 0; s.big = {}; s.free = {w for k, w, _ in W if k == "free"}; s.abc = all(w.translate(None, ABC) != w for k, w, _ in W)
    def say(s, where, what): k = (where, what); s.F[k] = s.F.get(k, 0) + 1
    def bytes(s, where, b, text, lib=False):   # one block
        if s.abc and len(b) > 4096 and not TABLE.search(where) and len(b.translate(None, ABC)) == len(b): return   # not a letter in it, so none of all that follows can be there: a cube of labels is 0, 1 and 2, and a tar of them holds a hundred times its size
        l = b.lower(); data = bool(CUBE.search(where)) or not text and bool(DATA.search(where))
        for kind, w, ok in s.W:
            if kind == "free" or kind == "store" and s.settings and re.search(r"(^|[/ ])" + re.escape(s.settings) + "$", where): continue
            i = l.find(w)
            while i >= 0:
                if (not ok or l[max(0, i - len(ok)):i] != ok) and not ((data and kind == "account" or (data or lib) and kind == "first name") and l[i - 1:i] not in (b"/", b"\\")): s.say(where, kind)
                i = l.find(w, i + 1)
        [s.say(where, "home " + m[1].decode()) for m in near(b, l, (b"/home/", b"users"), HOME, 12) if m[1].lower() not in FREE | s.free and m[1].strip(b"x") and not lib and not (text is False and len(m[1]) < 3)]
        if b"claude.md" in l: s.say(where, "CLAUDE.md")
        if b"repo" in l and PRIV.search(b): s.say(where, "it says that it is private")
        if TABLE.search(where) and (PLACE.search(b) or HELD.search(where) and any(map(told, b.split(b"\n")))): s.say(where, "a table whose words tell which columns are meant")
        [s.say(where, "a key: " + m[0][:6].decode()) for m in near(b, l, KEYS, KEY, 40) if not data and not (lib and re.fullmatch(rb"(ghs_[a-z_]+|AKIA.*)", m[0]))]
        if text and not lib and b"@" in b: [s.say(where, "mail " + m[0].decode()) for m in near(b, l, (b"@",), MAIL) if not MFREE.search(m[0]) and m[0].lower() not in s.free]
    def name(s, where, n):
        p = n.split("\n")[0]; d = DOCS.search(p)
        if d and not OPEN.search(p) and not LIBS.search(p): s.say(where.split(": ")[0] + ": " + p[:d.end(1)], "a folder that stays at home")
        s.T is not None and s.T.append((None, n)); s.bytes(where + " (its name)", n.encode("utf8", "replace"), False)
    def stream(s, where, f, depth=0):
        h = f.read(1 << 16); s.n += len(h); g = Again(h, f)
        if h[:4] == b"\x28\xb5\x2f\xfd":
            return s.stream(where, unzst(g), depth)
        if h[:2] == b"\x1f\x8b" and h[2:3] == b"\x08":
            import gzip; s.bytes(where, h[:300], False)
            try: return s.stream(where, gzip.GzipFile(fileobj=g), depth)
            except (OSError, EOFError): return s.say(where, "a gz that cannot be read")
        if h[257:262] == b"ustar":
            with tarfile.open(fileobj=g, mode="r|") as t:
                for m in t:
                    s.name(f"{where}: {m.name}", m.name + "\n" + m.linkname + "\n" + "\n".join(f"{v}" for v in m.pax_headers.values()))
                    if {m.uname, m.gname} - {"", "root"}: s.name(where, m.uname + "\n" + m.gname); s.say(where, "an owner's name in the tar: make it with --owner=0 --group=0 --numeric-owner")
                    if m.isfile(): s.stream(f"{where}: {m.name}", t.extractfile(m), depth + 1)
            return
        if h[:4] == b"PK\x03\x04":
            q = tempfile.SpooledTemporaryFile(1 << 27); shutil.copyfileobj(g, q, 1 << 22); q.seek(0)
            try:
                z = zipfile.ZipFile(q); s.bytes(where, z.comment, True)
                for i in z.infolist(): s.name(f"{where}: {i.filename}", i.filename); i.is_dir() or i.flag_bits & 1 or s.stream(f"{where}: {i.filename}", z.open(i), depth + 1)
                return
            except zipfile.BadZipFile: q.seek(0); g = q
        if h[:6] == b"\x93NUMPY" and re.search(rb"'descr': '[<>|=][fiub]\d", h[:300]): s.n += (1 << 20); return s.bytes(where, g.read(1 << 20), False)   # (an array of numbers: its first MB; packed masks are a hundred times their size)
        text, lib, last = b"\0" not in h, bool(LIBS.search(where)), b""; home = s.T is not None and not DATA.search(where) and not CUBE.search(where) and len(h.translate(None, PRINT)) <= len(h) * .1   # (crops of a scan hold no \0 either)
        while True:
            b = g.read(1 << 25)
            if not b: break
            if home and len(b) < 1 << 20 and not last and s.nt < 2e8: s.T.append((where, b)); s.nt += len(b)
            elif home: s.big.setdefault(where, set()).update(re.split(rb"[\s,;\"']+", re.sub(rb"\d+", b"0", last + b)))
            s.n += len(b); s.bytes(where, last + b, text, lib); last = b[-300:] if len(b) == 1 << 25 else b""
class Net(io.RawIOBase):   # a file behind a link, to its last byte: where the line breaks it is taken up again; a file cut short never counts as one that was looked at
    def __init__(s, u): s.u, s.at, s.size, s.f = u, 0, None, None; s.open()
    def readable(s): return True
    def open(s):
        s.f = urllib.request.urlopen(urllib.request.Request(s.u, headers={"User-Agent": "python", **({"Range": f"bytes={s.at}-"} if s.at else {})}), timeout=60)
        if s.at and s.f.status != 206: raise SystemExit("the other end cannot go on from the middle")
        n = s.f.headers.get("Content-Length"); s.size = s.size if s.at or n is None else int(n)
    def read(s, n=-1):
        for i in range(12):
            try:
                if s.f is None: s.open()
                b = s.f.read(n if n is not None and n >= 0 else 1 << 25)
                if b or n == 0: s.at += len(b); return b if n is not None and n >= 0 else b + s.read()
                if s.size is None or s.at >= s.size: return b""
            except (OSError, http.client.HTTPException) as e:
                if getattr(e, "code", 0) in (401, 403, 404): raise SystemExit(f"the link is no longer good at {s.at} of {s.size} bytes")   # (an hour old)
            s.f = None; time.sleep(min(30, 2 * i))
        raise SystemExit(f"the line broke at {s.at} of {s.size} bytes, twelve times")
class Again(io.RawIOBase):   # a stream whose first bytes were looked at already
    def __init__(s, h, f): s.h, s.f = h, f
    def readable(s): return True
    def read(s, n=-1):
        if n is None or n < 0: out = s.h + s.f.read(); s.h = b""; return out
        L = [s.h[:n]]; s.h = s.h[n:]; n -= len(L[0])
        while n > 0:
            b = s.f.read(n)
            if not b: break
            L.append(b); n -= len(b)
        return b"".join(L)
DROP = re.compile(r"(^|/)(CLAUDE\.md|\.git|__pycache__)(/|$)|\.pyc$"); gone = lambda n: DROP.search(n) or DOCS.search(n) and not OPEN.search(n) and not LIBS.search(n)
def mute(n, b):   # a table without the words that tell which columns are meant
    if not TABLE.search(n): return b
    return b"\n".join(b"\t".join(l.split(b"\t")[:-1] + [b""]) if HELD.search(n) and told(l) else b"# -" if l[:1] == b"#" and PLACE.search(l) else b"\t".join(b"" if PLACE.search(c) else c for c in l.split(b"\t")) for l in b.split(b"\n"))
def wash(W, b):   # one file's bytes
    A = [re.escape(w) for k, w, _ in W if k == "account"]; T = [re.escape(w) for k, w, _ in W if k == "store"]; N = [re.escape(w) for k, w, _ in W if k == "first name"]; l = b.lower()
    if b[:4] == b"PK\x03\x04" or not any(w in l for k, w, _ in W if k in ("account", "store", "first name")) and b"claude.md" not in l: return b
    if b"\0" in b[:1 << 16]:
        for w in A + T + [rb"(?<=[/\\]home[/\\])" + w for w in N]: b = re.sub(b"(?i)" + w, lambda m: b"x" * len(m[0]), b)
        return b
    for w in A + N: b = re.sub(rb"(?i)(?:\b[a-z]:|/mnt/[a-z]|/[a-z])?[/\\]+(?:Users|home)[/\\]+" + w + rb"\b", b"~", b)
    for w in A: b = re.sub(b"(?i)" + w, b"me", b)
    for w in T: b = re.sub(b"(?i)" + w, b"our/store", b)
    return re.sub(rb"(?i)claude\.md", b"the notes", b)
def opened(f):
    h = f.read(512); g = Again(h, f)
    if h[:4] == b"\x28\xb5\x2f\xfd": return unzst(g), ".zst"
    if h[:3] == b"\x1f\x8b\x08": import gzip; return gzip.GzipFile(fileobj=g), ".gz"
    return g, ""
def clean(W, f, o, kind):
    import gzip
    if kind == ".zst": import zstandard
    f, _ = opened(f); o = zstandard.ZstdCompressor(level=12, threads=4).stream_writer(o, closefd=False) if kind == ".zst" else gzip.GzipFile("", "wb", 9, o, 0) if kind == ".gz" else o
    with tarfile.open(fileobj=f, mode="r|") as t, tarfile.open(fileobj=o, mode="w|", format=tarfile.GNU_FORMAT) as u:
        for m in t:
            if gone(m.name): continue
            m.uid = m.gid = 0; m.uname = m.gname = ""; m.pax_headers = {}; m.name, m.linkname = (wash(W, x.encode()).decode() for x in (m.name, m.linkname))
            if not m.isfile(): u.addfile(m); continue
            b = t.extractfile(m).read(); q, k = opened(io.BytesIO(b)); h = q.read(512) if len(b) > 512 or k else b""
            if h[257:262] == b"ustar": c = io.BytesIO(); clean(W, io.BytesIO(b), c, k); b = c.getvalue()
            elif not k:
                if b"\0" not in b[:1 << 16] and PRIV.search(b): continue
                b = wash(W, mute(m.name, b))
            m.size = len(b); u.addfile(m, io.BytesIO(b))
    if kind: o.close()
def main(a):
    W, bad = words(a[0]), 0; settings = ""
    if a[1:2] == ["--settings"]: settings = a[2]; del a[1:3]
    T, B = [], {}; texts = a[2] if a[1:2] == ["--texts"] else ""
    if texts: del a[1:3]
    if a[1:2] == ["--clean"]:
        with (sys.stdin.buffer if a[3] == "-" else urllib.request.urlopen(a[3], timeout=120) if "://" in a[3] else open(a[3], "rb")) as f, open(a[2], "wb") as o: clean(W, f, o, ".gz" if a[2].endswith(("gz",)) else ".zst" if a[2].endswith(".zst") else "")
        a = [a[0], a[2]]
    S = [l.rstrip("\n").split("\t") for l in sys.stdin] if a[1:] == ["-"] else [(f, f) for f in a[1:]]
    for n, u in S:
        k = Look(W); k.settings = settings; k.T = T if texts else None; k.big = B
        with (Net(u) if "://" in u else open(u, "rb")) as f: s = f; k.name(n, os.path.basename(n)); k.stream(n, f); [k.bytes(f"{n} (after its end)", b, False) for b in iter(lambda: f.read(1 << 25), b"")]   # (what stands behind a tar's last file is looked at too)
        D = {}
        for (w, x), c in k.F.items(): D.setdefault(x, []).append((w, c))
        for x, L in sorted(D.items()): print(f"REFUSED\t{n}\t{x}\t{len(L)} places, first: {L[0][0][len(n):][:120] or 'itself'}")
        print(f"{'REFUSED' if D else 'CLEAN'}\t{n}\t{k.n / 1e6:.1f} MB looked at", flush=True); bad |= bool(D)
    if texts:
        for w, b in B.items(): print(f"BIG\t{w}\ta text of over 1 MB: its {len(b)} different words only"); T.append((w, b"\n".join(sorted(b))))
        with tarfile.open(texts, "w:gz", format=tarfile.GNU_FORMAT) as t:
            for w, b in [("names of the files", "\n".join(n for w, n in T if w is None).encode("utf8", "replace"))] + [q for q in T if q[0]]: i = tarfile.TarInfo(w.replace("\\", "/")); i.size = len(b); t.addfile(i, io.BytesIO(b))
    return bad
if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
