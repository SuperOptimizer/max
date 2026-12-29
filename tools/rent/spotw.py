"""spotw.py start | stop | talk | daemon: the rented machine's side of spot.py (which sends it here; Python's own library only). Everything under $SPOT_ROOT (/root/spot):
  job.json     what spot.py sent: files to fetch (signed links, hashes), the commands, limits
  todo/P.json  a piece leased to this machine; gone when its result is packed
  out/P/       the result of piece P as the job writes it; out/P.ok says it is whole, out/P.bad (text) that it failed
  keep/        what costs more than minutes to make (votes, label volumes, saves, kernel caches): a file that appears here whole (by a rename or a hard link, never written in place) is sent off
               under its path, small ones first, and lies here again on the next machine
  ship/        packed results until the other side has them, checked
The job is one command: "each" is run once a piece (PIECE, ARG, OUT, KEEP in its environment; "prep" runs up to "ahead" pieces before it), or "serve" runs all the time and looks into todo/ itself.
talk: one JSON in, one JSON out (spot.py calls it over ssh, once a minute or oftener). The machine never holds a key of ours: links are good for one file and one hour. If nobody calls, it works on through its leases
and keeps the results; with nothing left to do for "idle" minutes it destroys itself, or, if results wait here, stops itself, which leaves the disk alone to pay."""
import collections, glob, hashlib, http.client, json, os, shutil, socket, subprocess, sys, tarfile, threading, time, urllib.request, urllib.error, zlib
from concurrent.futures import ThreadPoolExecutor
R = os.environ.get("SPOT_ROOT", "/root/spot"); NT = os.name == "nt"; MU = threading.RLock(); T0 = time.time()
p = lambda *a: os.path.join(R, *a)
def log(*a):
    with open(p("w.log"), "a") as f: f.write(time.strftime("%d %H:%M:%S ", time.gmtime()) + " ".join(map(str, a)) + "\n")
def put(f, o):
    t = f"{f}.{threading.get_ident()}.t"
    with open(t, "w") as g: json.dump(o, g)
    for i in range(50):
        try: return os.replace(t, f)
        except PermissionError: time.sleep(.02)   # (Windows, in the tests: someone reads it)
def load(f, d=None):
    try:
        with open(f) as g: return json.load(g)
    except (OSError, ValueError): return d
def text(f, n=300):
    try:
        with open(f, errors="replace") as g: return g.read()[-n:]
    except OSError: return ""
ASK, KNOWN = socket.getaddrinfo, {}
def known(*a, **k):   # a name that cannot be looked up just now has the address it had before
    q = repr((a, k))
    try: KNOWN[q] = ASK(*a, **k)
    except OSError:
        if q not in KNOWN: raise
    return KNOWN[q]
socket.getaddrinfo = known
def gone(*F):
    for f in F:
        try: os.remove(f)
        except OSError: pass
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as g:
        while b := g.read(1 << 22): h.update(b)
    return h.hexdigest()
def net(k=0):   # bytes in (0) or out (8) since the machine's start
    try: return sum(int(l.split(":")[1].split()[k]) for l in open("/proc/net/dev") if ":" in l and "lo:" not in l)
    except OSError: return 0

def cores():   # this machine's own share of the processors: a rented part sees all of the host's
    for f in ("cpu.max", "cpu/cpu.cfs_quota_us"):
        try:
            q = text("/sys/fs/cgroup/" + f).split(); n = int(q[0]) / int(q[1] if len(q) > 1 else text("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
            if n > 0: return max(1, int(n))
        except (OSError, ValueError, IndexError): pass
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()

def power(sec=1.5):   # MB/s that all of its processors together pack with zlib: told at the start, for a host may hold a rented part back, or be ten years old
    b, end, n = b" ".join(b"%d" % (i * i * 7919 % 1000003) for i in range(40000)), time.time() + sec, cores()
    def one(_):
        k = 0
        while time.time() < end: zlib.compress(b, 6); k += len(b)
        return k
    with ThreadPoolExecutor(n) as ex: return round(sum(ex.map(one, range(n))) / 1e6 / sec)

def used():   # seconds of processors this machine has used
    v = text("/sys/fs/cgroup/cpu.stat", 4000).split(); return int(v[v.index("usage_usec") + 1]) / 1e6 if "usage_usec" in v else int(text("/sys/fs/cgroup/cpuacct/cpuacct.usage")) / 1e9

# ---- fetching: many connections, goes on where it stopped, checked before it has its name
def ask(url, a=None, b=None, tries=8):
    for t in range(tries):
        try:
            h = {"User-Agent": "python"}
            if a is not None: h["Range"] = f"bytes={a}-{b - 1}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r: d = r.read()
            if a is None or len(d) == b - a: return d
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 410): raise
        except (OSError, http.client.HTTPException): pass   # (an answer cut short is no OSError)
        time.sleep(min(20, 1 + 2 * t))
    raise OSError("cannot read " + url.split("?")[0])
ONE = collections.defaultdict(threading.Lock)   # (a file wanted from two sides at once comes once)
def fetch(f):
    with MU: l = ONE[f["sha256"]]
    with l: return bring(f)
def bring(f, n=16, P=8 << 20):
    """f: {url, sha256, size, to | unpack}: into its place; True if it was fetched, False if that was done before"""
    k = f["sha256"][:16]; to = p(f["to"]) if f.get("to") else p("dl", k); mark = p("dl", k + ".ok"); part, had = to + ".part", to + ".had"
    at = f.get("to") or f.get("unpack") or ""; been = text(mark, 1 << 20).split("\n") if os.path.exists(mark) else None   # (the mark tells the places where these bytes were put; one that tells none stands for all)
    if been is not None and (at in been or not any(been)) and not (f.get("here") and not os.path.exists(to)): return False   # (a second name for the same bytes, the empty file above all, is a file of its own; "here": by hand, also when it was there and is gone)
    os.makedirs(os.path.dirname(to), exist_ok=True)
    for again in range(3):
        have = set(text(had, 1 << 24).split()) if os.path.exists(part) else set(); K = [i for i in range(-(-f["size"] // P)) if str(i) not in have]
        if not os.path.exists(part):
            with open(part, "wb") as g: g.truncate(f["size"])
        with open(part, "r+b") as g, open(had, "a") as w, ThreadPoolExecutor(n) as ex:
            m = threading.Lock()
            def one(i):
                b = ask(f["url"], i * P, min(f["size"], (i + 1) * P))
                with m: g.seek(i * P); g.write(b); g.flush(); w.write(f"{i}\n"); w.flush()
            list(ex.map(one, K))
        if sha(part) == f["sha256"]: break
        log("wrong hash, again:", to); gone(part, had)
    else: raise OSError("wrong hash three times: " + to)
    gone(had)
    if f.get("unpack"): os.makedirs(p(f["unpack"]), exist_ok=True); untar(part, p(f["unpack"])); gone(part)
    else: os.replace(part, to)
    with open(mark, "a") as g: g.write(at + "\n")
    return True
def untar(f, d):
    with open(f, "rb") as g: z = g.read(4) == b"\x28\xb5\x2f\xfd"
    if z:
        z = subprocess.Popen(["zstd", "-dc", "--long=31", f], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=z.stdout, mode="r|") as t: t.extractall(d, filter="tar")
        z.stdout.read()
        if z.wait(): raise OSError("zstd: " + f)
    else:
        with tarfile.open(f) as t: t.extractall(d, filter="tar")
def pack(d, f):   # a result's folder as one file
    if shutil.which("zstd"):
        with open(f + ".part", "wb") as g:
            z = subprocess.Popen(["zstd", "-q", "-3", "-T4", "-c"], stdin=subprocess.PIPE, stdout=g)
            with tarfile.open(fileobj=z.stdin, mode="w|") as t: t.add(d, ".")
            z.stdin.close()
            if z.wait(): raise OSError("zstd")
    else:
        with tarfile.open(f + ".part", "w:gz", compresslevel=1) as t: t.add(d, ".")
    os.replace(f + ".part", f)
PACE = [0., 0., threading.Lock()]   # MB/s that may be sent (0: all the line gives), and when the next part may start
BODY = lambda b: b   # (at home: wire.body, a little at a time under the limit of its line)
def pace(n):
    if not PACE[0]: return
    with PACE[2]: t = max(time.time(), PACE[1]); PACE[1] = t + n / 1e6 / PACE[0]
    time.sleep(max(0, t - time.time()))
def send(f, up):
    """up: {href, header} of a signed link: the whole file, or in parts (header: chunk_size and 1, 2 ..). The parts' tags, or []"""
    h, S = up.get("header") or {}, os.path.getsize(f); n = int(h.get("chunk_size", 0)); P = {int(k): v for k, v in h.items() if k.isdigit()}
    def one(u, a, k, hd={}):
        for t in range(6):
            try:
                with open(f, "rb") as g: g.seek(a); b = g.read(k)
                pace(len(b))
                with urllib.request.urlopen(urllib.request.Request(u, method="PUT", data=BODY(b), headers={**hd, "Content-Length": str(len(b))}), timeout=300) as r: return r.headers.get("ETag") or ""
            except urllib.error.HTTPError as e:
                if e.code in (400, 401, 403): raise
            except (OSError, http.client.HTTPException): pass
            time.sleep(2 + 3 * t)
        raise OSError("cannot send")
    if not P: one(up["href"], 0, S, h); return []
    with ThreadPoolExecutor(6) as ex: return [dict(partNumber=i, etag=e) for i, e in zip(sorted(P), ex.map(lambda i: one(P[i], (i - 1) * n, min(n, S - (i - 1) * n)), sorted(P)))]

# ---- the daemon owns all state; talk leaves it notes in in/ and reads status.json
class Daemon:
    def __init__(s):
        for d in ("todo", "out", "keep", "ship", "in", "dl", "job", "log"): os.makedirs(p(d), exist_ok=True)
        s.J = load(p("job.json")); s.S = load(p("state.json")) or dict(lease=[], begun={}, secs={}, ship={}, sent={}, bad={}, dropped=[]); s.stage, s.err, s.card, s.net, s.seq = "files", "", "", 0, 0
        s.job = None; s.run = {}; s.busy = set(); s.lost = s.mute = 0; s.G = []; s.U = []; s.links = {}; s.late = False; s.last = 0; s.called = s.worked = time.time()
        for f in s.S["ship"].values(): f.pop("put", None)   # (a link half used before a fall: ask for a new one)
        s.S["lease"] = [n for n in s.S["lease"] if n not in s.S["ship"] and os.path.exists(p("todo", n + ".json"))]   # (it fell while packing; what is still ours is told again)
        for q in text(p("pids"), 1 << 20).split():   # what a daemon that fell left running: by its environment, for numbers are used again
            try:
                with open(f"/proc/{q}/environ", "rb") as g: b"SPOT_ROOT=" in g.read() and os.killpg(int(q), 9)
            except OSError: pass
        gone(p("pids"))
    def save(s):
        with MU: put(p("state.json"), s.S)
    def bg(s, f, *a): threading.Thread(target=f, args=a, daemon=True).start()
    # -- first: is the machine any good? Beside the files' own traffic: the best second of the first eight
    def check(s):
        J, S0 = s.J, s.J.get("probe"); m = J.get("min_net", 0); old = os.path.exists(p("passed"))   # (it was good enough once: a daemon that began anew does not measure beside the work)
        try: q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.free,power.limit,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=30); s.card = (q.stdout or q.stderr).strip()[:200]; ok = q.returncode == 0
        except (OSError, subprocess.TimeoutExpired) as e: s.card = f"no nvidia-smi: {e}"[:200]; ok = False
        if J.get("gpu") and not ok: s.err = "card: " + s.card; return
        try: M = {l.split(":")[0]: int(l.split()[1]) / 1e6 for l in open("/proc/meminfo")}; f, n = M["MemAvailable"], J.get("ram", 0) * .8
        except (OSError, KeyError): f = n = 0
        if not old:
            w = s.power; m0 = J.get("min_cpu", 0); s.card += f"; {cores()} cores, {w} MB/s"
            if w < m0: s.err = f"cpu: {w} MB/s packed by its {cores()} cores, wanted {m0}"; return
        if f < n and not old: s.err = f"memory: {f:.0f} GB free of the host's {M['MemTotal']:.0f}, wanted {n:.0f}"; return   # (vast sells a share; what the host itself or others hold can be more than the rest)
        if old or not (m and S0): return
        end = time.time() + 8; a = net(); N = 1 << 22
        def pull(i):
            while time.time() < end:
                k = (i * 7 + int(time.time() * 9)) % (S0["size"] // N)
                try: ask(S0["url"], k * N, (k + 1) * N, 1)
                except OSError: pass
        for i in range(24): s.bg(pull, i)
        while time.time() < end and s.net < 2 * m: time.sleep(1); b = net(); s.net = max(s.net, (b - a) / 1e6); a = b
        end = 0   # (fast enough: no more traffic for it)
        if s.net < m: s.err = f"net: {s.net:.0f} MB/s, wanted {m}"
    def files(s):
        F = s.J.get("files", []); bad = []; s.power = 0 if os.path.exists(p("passed")) else power(); s.bg(s.check)   # (the processors first, alone: hashing and unpacking would lower the figure)
        def one(f):
            t = time.time(); n = f.get("to") or f.get("unpack")
            try:
                if not fetch(f): return
                log("fetched", n, f"{f['size'] / 1e6:.0f} MB {time.time() - t:.1f} s")
                if n.startswith("keep/"):
                    with MU: s.S["sent"][n] = stamp(p(n))   # (it came from there)
                    s.save()
            except Exception as e: bad.append(f"file {n}: {e}"[:300]); log(bad[-1])
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, [f for f in F if not f.get("late")])); L = [ex.submit(one, f) for f in F if f.get("late")]
            for c in [] if bad else s.J.get("setup", []):
                r = subprocess.run(c, shell=True, cwd=p("job"), env=s.env(), capture_output=True, text=True); log("setup:", c[:80], "code", r.returncode, (r.stdout + r.stderr)[-300:])
                if r.returncode: bad.append(f"setup: {c[:80]}: {(r.stdout + r.stderr)[-200:]}"); break
            if bad: s.err = s.err or bad[0]; return
            if not s.err: open(p("passed"), "w").close(); s.stage = "work"; s.last = s.worked = time.time(); log(f"ready to work, {time.time() - T0:.0f} s after the start")
            [f.result() for f in L]
        if bad: s.err = bad[0]
        s.late = True; open(p("late.ok"), "w").close()   # (a job that needs all of keep/ waits for this file)
    # -- the work
    def env(s, **k): return {**os.environ, "SPOT_ROOT": R, "CORES": str(cores()), "TODO": p("todo"), "OUTS": p("out"), "KEEP": p("keep"), "LINKS": p("links.json"), **s.J.get("env", {}), **k}
    def start(s, c, lg, **k):
        with open(p(lg), "ab") as g, open(p("pids"), "a") as w: q = subprocess.Popen(c, shell=True, cwd=p("job"), env=s.env(**k), stdout=g, stderr=g, stdin=subprocess.DEVNULL, start_new_session=not NT); w.write(f"{q.pid}\n"); return q
    def kill(s, q):
        try: subprocess.run(["taskkill", "/F", "/T", "/PID", str(q.pid)], capture_output=True) if NT else os.killpg(q.pid, 9)
        except OSError: pass
    def each(s):   # one piece after the other, the next ones' data beside it
        J, prep, L = s.J, {}, {}; vars_ = lambda n: dict(PIECE=n, ARG=json.dumps(load(p("todo", n + ".json"), {}).get("arg")), OUT=p("out", n))
        def left(n):   # what a machine that is gone had kept of this piece: it goes on from there (and begins from nothing if that cannot be had)
            try:
                for f in load(p("todo", n + ".json"), {}).get("left", []):
                    if fetch(f):
                        with MU: s.S["sent"][f["to"]] = stamp(p(f["to"]))   # (it came from there)
                        log("fetched", f["to"], "for", n)
            except Exception as e: log("what was kept of", n, "does not come:", e)
        def ready(n):
            if load(p("todo", n + ".json"), {}).get("left") and n not in L: L[n] = threading.Thread(target=left, args=(n,), daemon=True); L[n].start()
            if n in L and L[n].is_alive(): return False
            if J.get("prep") and n not in prep: os.makedirs(p("out", n), exist_ok=True); prep[n] = s.start(J["prep"], f"log/{n}.txt", **vars_(n))
            return n not in prep or prep[n].poll() is not None
        while s.stage != "work": time.sleep(.2)
        while True:
            with MU: N = [n for n in s.S["lease"] if not any(os.path.exists(p("out", n + e)) for e in (".ok", ".bad"))]
            for n in N[1:1 + J.get("ahead", 2)]: ready(n)
            if not N: time.sleep(.2); continue
            n = N[0]; t = time.time()
            with MU:
                if n not in s.S["lease"]: continue
                s.S["begun"][n] = t
            shutil.rmtree(p("out", n), ignore_errors=True) if n not in prep else None; os.makedirs(p("out", n), exist_ok=True)
            while not ready(n): time.sleep(.1)
            q = prep.pop(n, None); r = q.returncode if q else 0
            if not r: s.run[n] = s.start(J["each"], f"log/{n}.txt", **vars_(n)); r = s.run[n].wait(); s.run.pop(n)
            s.S["secs"][n] = max(.1, round(time.time() - t, 1))
            with open(p("out", n + (".bad" if r else ".ok")), "w") as g: g.write(f"code {r}: {text(p('log', n + '.txt'))}" if r else "")
    def ship(s, key, f, kind, **k):   # a file that is to leave: its hash, then it waits for a link
        d = dict(path=f, sha256=sha(f), size=os.path.getsize(f), kind=kind, **k)
        if k.get("stamp", "") and stamp(f) != k["stamp"]: return   # (written while it was read: no file ever had this hash and this size. The next round takes it)
        with MU: s.S["ship"][key] = d
        s.save()
    def packed(s, n):
        try:
            f = p("ship", n + (".tar.zst" if shutil.which("zstd") else ".tar.gz")); w = s.S["secs"].pop(n, None) or s.S["begun"].get(n) and max(.1, round(time.time() - s.S["begun"][n], 1)) or 1; pack(p("out", n), f); s.ship(n, f, "piece", secs=w, ext=f[f.rindex(".tar"):])
            with MU: s.S["lease"].remove(n); s.S["begun"].pop(n, None); gone(p("out", n + ".ok"), p("todo", n + ".json"))
            shutil.rmtree(p("out", n), ignore_errors=True); s.save()
        except Exception as e:
            log("packing failed", n, e)
            with open(p("out", n + ".bad"), "w") as g: g.write(f"packing: {e}")
        s.busy.discard(n)
    def kept(s, k, f, st):
        try: s.ship(k, f, "keep", stamp=st)
        except OSError as e: log("keep", f, e)
        s.busy.discard(k)
    def sender(s):   # three of these: results before keep/, small before large
        while True:
            with MU:
                K = sorted((k for k in s.links if k in s.S["ship"]), key=lambda k: (s.S["ship"][k]["kind"] != "piece", s.S["ship"][k]["size"])); k = K[0] if K else None; up = s.links.pop(k, None); f = s.S["ship"].get(k)
                if f: f["put"] = 0
            if not f: time.sleep(.3); continue
            t = time.time()
            try: g = send(f["path"], up); f.update(put=1, tags=g, oid=up.get("oid"), at=round(time.time(), 2)); s.mute = 0; log("sent", k, f"{f['size'] / 1e6:.1f} MB {time.time() - t:.1f} s")
            except Exception as e: f.pop("put", None); s.mute = s.mute or t; log("sending", k, "failed:", e)   # (mute: nothing has gone out since then)
            s.save()
    def note(s, d):   # what talk brought
        s.called = time.time()
        with MU:
            S = s.S
            for q in d.get("lease", []):
                if not any(q["name"] in S[x] for x in ("lease", "ship", "bad")): put(p("todo", q["name"] + ".json"), q); S["lease"].append(q["name"])
                elif q["name"] in S["lease"] and q["name"] not in S["begun"] and (q.get("left") or q != load(p("todo", q["name"] + ".json")) and not os.path.exists(p("out", q["name"]))): put(p("todo", q["name"] + ".json"), q)   # (its links are new, or its line in the list was changed)
            for n in d.get("drop", []):   # (given back unless it is begun)
                if n in S["lease"] and n not in S["begun"] and not os.path.exists(p("out", n)): gone(p("todo", n + ".json")); S["lease"].remove(n); S["dropped"].append(n)
            S["dropped"] = [n for n in S["dropped"] if n not in d.get("dropack", [])]
            for n in d.get("badack", []): S["bad"].pop(n, None)
            for k in d.get("ack", []):   # (it lies there, checked)
                if k in S["ship"] and S["ship"][k]["kind"] == "keep" and d.get("ackof", {}).get(k, S["ship"][k]["sha256"]) != S["ship"][k]["sha256"]: continue   # (it says yes to what the file was a moment ago, while it was still being written: the whole one is still to go)
                f = S["ship"].pop(k, None)
                if f and f["kind"] == "piece": gone(f["path"])
                elif f: S["sent"][k] = f["stamp"]
            for k in d.get("again", []): S["ship"].get(k, {}).pop("put", None)   # (it did not arrive whole)
            for k, up in d.get("links", {}).items():
                if k in S["ship"] and "put" not in S["ship"][k]: s.links[k] = up
            if d.get("read"): put(p("links.json"), d["read"])
            if d.get("deadline") and not NT and not s.J.get("guest"):
                with open("/root/deadline", "w") as g: g.write(str(int(d["deadline"])))
            if d.get("restart"): log("asked to begin the job again"); [s.kill(q) for q in [s.job, *s.run.values()] if q]
            s.seq = d.get("seq", s.seq)
        s.save()
    def look(s):   # one round
        for f in sorted(glob.glob(p("in", "*.json"))): d = load(f); gone(f); d and s.note(d)
        J, S = s.J, s.S
        if s.err: return
        if s.stage == "work" and J.get("serve") and (s.job is None or s.job.poll() is not None):
            if s.job: s.lost += 1; log("the job ended, code", s.job.returncode); s.kill(s.job)   # (and what it left running)
            if s.lost > 3: s.err = "the job ends again and again: " + text(p("log", "job.txt")); return
            for n in S["lease"]:   # what it left half done begins anew
                if n not in s.busy and not os.path.exists(p("out", n + ".ok")) and not os.path.exists(p("out", n + ".bad")): shutil.rmtree(p("out", n), ignore_errors=True); S["begun"].pop(n, None)
            s.job = s.start(J["serve"], "log/job.txt")
        for n in list(S["lease"]):
            if n in s.busy: continue
            if J.get("serve") and n not in S["begun"] and (os.path.isdir(p("out", n)) or os.path.exists(p("out", n + ".begun"))): S["begun"][n] = time.time(); gone(p("out", n + ".begun"))
            if os.path.exists(p("out", n + ".bad")):
                try:   # what it wrote goes home beside keep/: its log and its smaller files, to be looked at
                    os.makedirs(p("keep", "failed"), exist_ok=True); f = p("keep", "failed", f"{n}-{time.strftime('%d%H%M%S', time.gmtime())}.tgz")
                    with tarfile.open(f + ".part", "w:gz") as t: [t.add(x, os.path.relpath(x, R)) for x in [*glob.glob(p("log", n + ".txt")), *glob.glob(p("log", "job.txt")), *glob.glob(p("out", n, "**"), recursive=True)] if os.path.isfile(x) and os.path.getsize(x) < 5e6]
                    os.replace(f + ".part", f)
                except OSError as e: log("failed piece:", e)
                with MU: S["bad"][n] = text(p("out", n + ".bad"), 400); S["lease"].remove(n); S["begun"].pop(n, None); gone(p("out", n + ".bad"), p("out", n + ".ok"), p("todo", n + ".json"))
                shutil.rmtree(p("out", n), ignore_errors=True); s.save()
            elif os.path.exists(p("out", n + ".ok")):
                if J.get("serve"): t = os.path.getmtime(p("out", n + ".ok")); S["secs"][n] = max(.1, round(t - max(s.last, min(os.path.getmtime(p("todo", n + ".json")), t)), 1)); s.last = max(s.last, t)   # (of "serve" we only see the ends: since the one before it, or since it came)
                s.lost = 0; s.busy.add(n); s.bg(s.packed, n)   # (a program that ends now and then but brings pieces is not given up)
        for d, _, F in os.walk(p("keep")):
            for x in F:
                f = os.path.join(d, x); k = os.path.relpath(f, R).replace("\\", "/")
                if x.endswith((".part", ".had", ".t")) or k in s.busy: continue
                try: st = stamp(f)
                except OSError: continue
                if S["sent"].get(k) != st and S["ship"].get(k, {}).get("stamp") != st and "put" not in S["ship"].get(k, {}): s.busy.add(k); s.bg(s.kept, k, f, st)
        for k, f in list(S["ship"].items()):   # (the job threw an old save away before it was sent)
            if f["kind"] == "keep" and "put" not in f and k not in s.busy and (not os.path.exists(f["path"]) or S["sent"].get(k) not in (None, f["stamp"]) and S["sent"][k] == stamp(f["path"])):   # (.. or it was caught half copied, over one that was sent already and is there again now, with its old date)
                with MU: S["ship"].pop(k)
        if S["lease"]: s.worked = time.time()
    def smi(s):
        while True:
            try: g = float(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split()[0]); s.G = (s.G + [g])[-24:]
            except (OSError, ValueError, IndexError, subprocess.SubprocessError): pass
            try: s.U = (s.U + [(time.time(), used())])[-24:]
            except Exception: pass
            time.sleep(5)
    def status(s):
        with MU:
            now = time.time(); S = s.S; f = lambda x: {k: v for k, v in x.items() if k not in ("path", "stamp")}
            d = dict(t=now, seq=s.seq, up=round(now - T0), stage=s.stage, err=s.err, net=round(s.net), card=s.card, gpu=round(sum(s.G) / len(s.G)) if s.G else None, cpu=round((s.U[-1][1] - s.U[0][1]) / max(1, s.U[-1][0] - s.U[0][0]), 2) if s.U else None, lease=list(S["lease"]), begun={n: round(now - t) for n, t in S["begun"].items() if n in S["lease"]},
                     ship={k: f(v) for k, v in S["ship"].items()}, bad=dict(S["bad"]), dropped=list(S["dropped"]), rx=net(), tx=net(8), lost=s.lost, late=s.late, mute=round(time.time() - s.mute) if s.mute else 0, disk=round(shutil.disk_usage(R).free / 1e9, 1))
        d["said"] = round(now - max([os.path.getmtime(x) for x in glob.glob(p("log", "*"))] or [T0])); put(p("status.json"), d)   # (said: seconds since the job last wrote a line)
    def alone(s):   # nobody calls and there is nothing to do: nobody shall pay for that
        w = s.J.get("idle", 20) * 60; now = time.time()
        if s.J.get("guest") or now - s.called < w or now - s.worked < w: return
        what = "stop" if s.S["ship"] else "destroy"; log("nothing to do and nobody calls:", what); own(what); s.worked = now
    def go(s):
        PACE[0] = s.J.get("rate", 0)
        if s.J.get("guest") and not NT: os.nice(15)   # (another's work goes first)
        for f in (s.smi, s.files, s.sender, s.sender, s.sender, *([s.each] if s.J.get("each") else [])): s.bg(f)
        while True:
            for f in (s.look, s.status, s.alone):
                try: f()
                except Exception as e: log("daemon:", f.__name__, type(e).__name__, e)
            time.sleep(.5)
def stamp(f): t = os.stat(f); return f"{t.st_size} {t.st_mtime:.2f}"
def own(what):   # with the key vast gives the container for itself alone (left in /root/.self by the start script)
    try:
        K = dict(l.strip().split("=", 1) for l in open("/root/.self")); u = f"https://console.vast.ai/api/v0/instances/{K['CONTAINER_ID']}/"; b = json.dumps({"state": "stopped"} if what == "stop" else {}).encode()
        with urllib.request.urlopen(urllib.request.Request(u, method="PUT" if what == "stop" else "DELETE", data=b, headers={"Authorization": "Bearer " + K["CONTAINER_API_KEY"], "Content-Type": "application/json"}), timeout=30) as r: log(what, r.status)
    except (OSError, KeyError) as e: log(what, "failed:", e)
def alone():   # one daemon a machine: it holds this lock, which goes when it dies. None if another has it
    f = open(p("lock"), "a+")
    try:
        if NT: import msvcrt; f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else: import fcntl; fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError: f.close()
def begin():   # unless one runs, and has said something in the last two minutes
    f = alone()
    if f: f.close()
    elif time.time() - os.path.getmtime(p("pid")) < 120 or time.time() - load(p("status.json"), {}).get("t", 0) < 120: return
    else: log("the daemon is stuck: ended"); os.kill(int(text(p("pid"))), 9); time.sleep(.5)
    with open(p("daemon.txt"), "ab") as g: subprocess.Popen([sys.executable, os.path.abspath(__file__), "daemon"], stdout=g, stderr=g, stdin=subprocess.DEVNULL, start_new_session=not NT, env={**os.environ, "SPOT_ROOT": R})
    log("daemon begins")
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "daemon":
        k = alone()
        if k:
            with open(p("pid"), "w") as g: g.write(str(os.getpid()))
            Daemon().go()
    elif c == "start": begin()
    elif c == "stop":   # before a changed job.json: the daemon ends, and the next one ends what it had running
        f = alone()
        while f is None:
            try: os.kill(int(text(p("pid"))), 9)
            except (OSError, ValueError): pass
            time.sleep(.2); f = alone()
    elif c == "talk":
        d = json.load(sys.stdin); d["seq"] = time.time(); os.makedirs(p("in"), exist_ok=True); begin(); put(p("in", f"{time.time():.6f}.json"), d); q = {}
        for i in range(80):
            q = load(p("status.json"), {})
            if q.get("seq") == d["seq"]: break
            time.sleep(.1)
        print(json.dumps(q))
