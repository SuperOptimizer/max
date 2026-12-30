"""python tests/spot.py [NAME ..]: tools/rent/spot.py with a made-up vast.ai and a made-up store, but the true spotw.py running in folders on this machine as the rented ones. No money, no network, no card.
The marks, for every test: each piece counts once and only once, with the right bytes in the store; nothing is left running; no machine is up without being known; and what the test itself says."""
import collections, glob, hashlib, http.server, io, json, os, random, re, shutil, subprocess, sys, tarfile, tempfile, threading, time, types
H = os.path.dirname(os.path.abspath(__file__)); T = tempfile.mkdtemp(prefix="spot-"); sys.path.insert(0, H + "/../tools/rent"); os.environ["SPOT"] = T + "/none"; os.mkdir(T + "/none"); open(T + "/none/settings.json", "w").write('{"store": "someone/box"}'); import spot, spotw
def left(own):   # what a test left running, of this run or of one that was cut off: known by the folder in its command line
    if os.name == "nt": L = json.loads(subprocess.run(["powershell", "-NoProfile", "-Command", "ConvertTo-Json @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'spot-' } | ForEach-Object { ,@($_.ProcessId, $_.CommandLine) })"], capture_output=True).stdout or b"[]")
    else: L = [(int(p), open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")) for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}/cmdline")]
    n = 0
    for d in [T] if own else [d for d in glob.glob(os.path.dirname(T) + "/spot-????????") if d != T and os.path.exists(d + "/test.pid") and not alive(d + "/test.pid")]:
        for p, c in L:
            if os.path.basename(d) in c and p != os.getpid(): n += 1; subprocess.run(["taskkill", "/F", "/PID", str(p)] if os.name == "nt" else ["kill", "-9", str(p)], capture_output=True)
        shutil.rmtree(d, ignore_errors=True)
    return n
def alive(f):   # (a test holds its own file open and locked: a number may be anybody's by now)
    try: g = open(f, "r+b")
    except OSError: return False
    with g:
        try: hold(g); return False
        except OSError: return True
def hold(g):
    if os.name == "nt": import msvcrt; g.seek(0); msvcrt.locking(g.fileno(), msvcrt.LK_NBLCK, 1)
    else: import fcntl; fcntl.flock(g, fcntl.LOCK_EX | fcntl.LOCK_NB)
PY = sys.executable; W = os.path.abspath(H + "/../tools/rent/spotw.py")
WORK = """import os,sys,json,time
n,a,o=os.environ['PIECE'],json.loads(os.environ['ARG']) or {},os.environ['OUT']
print('begin',n,flush=True); time.sleep(a.get('s',.3))
if a.get('bad'): sys.exit('this piece is bad')
open(o+'/r.txt','w').write(n*a.get('k',50))
for i in range(a.get('slabs',0)):   # work in steps: what lies in keep/ is not done again
    f=os.environ['KEEP']+'/slab-%s-%d'%(n,i)
    if os.path.exists(f): continue
    time.sleep(1); open(os.path.dirname(os.path.abspath(__file__))+'/made.txt','a').write('%s %d\\n'%(n,i)); open(f+'.t','w').write(n*50+str(i)); os.replace(f+'.t',f)
if 'save' in a: f=os.environ['KEEP']+'/save-%04d.bin'%a['save']; open(f+'.t','w').write(n*200000); os.replace(f+'.t',f)
"""
SERVE = """import os,json,time
t,o=os.environ['TODO'],os.environ['OUTS']
while True:
    if os.path.exists(t+'/boom.json'): raise SystemExit('boom')
    for f in sorted(os.listdir(t)):
        n=f[:-5]
        if not f.endswith('.json') or os.path.exists(f'{o}/{n}') or os.path.exists(f'{o}/{n}.ok'): continue
        print('begin',n,flush=True); os.makedirs(f'{o}/{n}'); time.sleep(.3); open(f'{o}/{n}/r.txt','w').write(n*50); open(f'{o}/{n}.ok','w').close()
    time.sleep(.1)
"""
class Net(http.server.BaseHTTPRequestHandler):   # the signed links' other end
    B = {}; spoil = set(); cut = set(); drip = set(); deaf = 0.
    def log_message(s, *a): pass
    def do_GET(s):
        b = Net.B.get(s.path[1:]); r = re.match(r"bytes=(\d+)-(\d+)", s.headers.get("Range") or ""); b = b and (b[int(r[1]):int(r[2]) + 1] if r else b); s.send_response(200 if b is not None else 404); s.send_header("Content-Length", str(len(b or b""))); s.end_headers(); b = b or b""
        if len(b) > 1000 and Net.drip and Net.drip.pop():   # (drip: an answer that comes a little at a time)
            try: [(s.wfile.write(b[i:i + 1000]), s.wfile.flush(), time.sleep(.3)) for i in range(0, len(b), 1000)]
            except OSError: s.close_connection = True
            return
        s.wfile.write(b[:len(b) // 2] if Net.cut and (Net.cut.pop() or 1) else b or b"")   # (cut: an answer that ends too early)
    def do_PUT(s):
        b = s.rfile.read(int(s.headers["Content-Length"])); k = s.path[1:]
        if time.time() < Net.deaf: s.send_response(500); s.send_header("Content-Length", "0"); return s.end_headers()
        if Net.spoil: Net.spoil.pop(); b = b[:-1] + b"!"
        Net.B[k] = b; s.send_response(200); s.send_header("ETag", "x"); s.send_header("Content-Length", "0"); s.end_headers()
SRV = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Net); threading.Thread(target=SRV.serve_forever, daemon=True).start(); U = f"http://127.0.0.1:{SRV.server_address[1]}/"
REAL = spot.Store
class Store:
    def __init__(s): s.F = {}; s.wiped = []; s.off = s.deaf = False; s.slow = 0
    def link(s, p):
        if p not in s.F: raise OSError(f"store: {p}: 404")
        return U + s.F[p][0]
    def links(s, F):
        for p, o, n in F:
            if o not in Net.B: raise OSError(f"store: {p}: 404")
        return [U + o for p, o, n in F]
    def tree(s, p=""): return {q: (*f, 0) for q, f in s.F.items() if q.startswith(p)}
    def lfs(s, F):
        if s.deaf: raise spot.Ours('store: timed out')
        return {o: None if o in Net.B else dict(href=U + o) if n < 1000000 else dict(href="join", header=dict(chunk_size="400000", **{str(i + 1): f"{U}{o}.{i + 1}" for i in range(-(-n // 400000))})) for o, n in F}
    def whole(s, o, n, up, tags):
        if tags: Net.B[o] = b"".join(Net.B.pop(f"{o}.{t['partNumber']}") for t in tags)
        if hashlib.sha256(Net.B.get(o, b"")).hexdigest() == o and len(Net.B[o]) == n: return True
        Net.B.pop(o, None); return False
    n = 0; till = 0.
    def shut(s, most=0): return max(0, s.till - time.time())
    def commit(s, F, gone=()):
        if s.off: raise OSError("store: away")
        if s.shut(): raise spot.Shut("store: shut")
        if any(p not in s.F for p in gone): raise spot.Refused("store: commit: 404 no such name")
        s.n += 1
        time.sleep(s.slow)
        for p, o, n in F: s.F[p] = (o, n)
        for p in gone: s.F.pop(p)
    def wipe(s, L): time.sleep(5 * s.slow); s.wiped += L; return True
class Vast:
    n = 100; od = False
    def __init__(s, n=6): s.I, s.off, s.gone, s.up, s.woken = {}, False, [], 1., []; s.O = [dict(id=i, machine_id=i, gpu_name="RTX 5090", min_bid=.2 + i / 100, storage_cost=.1, inet_down_cost=.001, dph_base=.5, verification="verified") for i in range(n)]
    def list(s):
        if s.off: raise OSError("no network")
        for i in s.I.values():
            if i["actual_status"] == "loading" and time.time() - i["start_date"] > s.up: i["actual_status"] = "running"
        return [dict(i) for i in s.I.values()]
    def offers(s, J, g, od=False): return [o for o in s.O if od <= s.od and o["machine_id"] not in [i["machine_id"] for i in s.I.values()]]
    def rent(s, o, J, label, bid, dead): Vast.n += 1; s.I[s.n] = dict(id=s.n, label=label, machine_id=o["machine_id"], verification=o["verification"], gpu_name=o["gpu_name"], start_date=time.time(), actual_status="loading", intended_status="running", dph_total=(bid or .5) + .01, dph_base=bid); return s.n
    def destroy(s, i):
        if s.off: raise OSError("no network")
        s.halt(i); s.I.pop(i, None) and s.gone.append(i); return True
    def halt(s, i):   # its processes end, as when a machine dies: the daemon, only while it holds its lock (a number of a process that has ended may be anybody's by now), and what it started
        r = f"{T}/m{i}"
        if not os.path.exists(r + "/pid"): return
        spotw.R = r; f = spotw.alone()
        if f: return f.close()
        q = open(r + "/pid").read(); subprocess.run(["taskkill", "/F", "/T", "/PID", q] if os.name == "nt" else ["pkill", "-9", "-P", q], capture_output=True); os.name == "nt" or subprocess.run(["kill", "-9", q])
    def stands(s, i): return [.2, .5]
    def dies(s, i): s.halt(i); s.I.pop(i)
    def outbid(s, i): s.halt(i); s.I[i].update(actual_status="exited", intended_status="stopped")
    def wake(s, i, bid): s.woken.append(i); s.I[i].update(actual_status="running", intended_status="running")
class Shell:
    cut = set(); err = {}
    def root(s, m): return f"{T}/m{m['id']}"
    def sh(s, m, a, b=b""):
        if m["id"] in s.cut or (not m.get("guest") and spot.V.I.get(m["id"], {}).get("actual_status") != "running"): raise OSError("ssh: cut")
        return subprocess.run([PY, s.root(m) + "/spotw.py", a], input=b, capture_output=True, env={**os.environ, "SPOT_ROOT": s.root(m)}, timeout=30).stdout
    def kit(s, m, J):
        r = s.root(m); os.makedirs(r, exist_ok=True); shutil.copy(W, r); J = {**J, "gpu": False, "min_net": 0}; json.dump(J, open(r + "/job.json", "w")); s.sh(m, "stop"); s.sh(m, "start"); return True
    def talk(s, m, d):
        r = s.root(m); q = {}; st = lambda: spot.read(r + "/status.json", {})
        if m["id"] not in s.cut and time.time() - st().get("t", 0) < 2:   # (as spotw's talk does it, without starting a Python each time)
            if not m.get("guest") and spot.V.I.get(m["id"], {}).get("actual_status") != "running": raise OSError("ssh: gone")
            d["seq"] = time.time(); end = time.time() + 5
            with open(f"{r}/in/{d['seq']}.t", "w") as g: json.dump(d, g)
            for i in range(50):   # (Windows' scanner may hold a new file for a moment)
                try: os.replace(f"{r}/in/{d['seq']}.t", f"{r}/in/{d['seq']:.6f}.json"); break
                except PermissionError: time.sleep(.05)
            while q.get("seq") != d["seq"] and time.time() < end: time.sleep(.05); q = st()
        else: q = json.loads(s.sh(m, "talk", json.dumps(d).encode()) or "{}")
        if spot.V.I.get(m["id"], {}).get("machine_id") in s.err: q["err"] = s.err[spot.V.I[m["id"]]["machine_id"]]
        if q: q["gpu"] = 0   # (another's work may be on this machine's card)
        return q
SEEN = spot.Run.unseen; spot.Run.every = spot.Run.beat = 0
def world(pieces, n=6, **J):
    global R; spot.D = tempfile.mkdtemp(prefix="state-", dir=T); spot.V, spot.ST, spot.SH = Vast(n), Store(), Shell(); Shell.cut = set(); Shell.err = {}; Net.spoil = set(); os.makedirs(spot.D + "/jobs"); f = spot.D + "/work.py"; open(f, "w").write(SERVE if J.pop("serves", 0) else WORK)
    c = f'"{PY}" "{f}"'; J = dict(dict(name="t", end="2099-01-01T00:00Z", cards=2, dollars=50, silent_max=.05, boot_max=.2, piece_min=20, hang_max=99, max_bid=.6), **J); J.setdefault("each", c) if "serve" not in J else J.update(serve=c)
    json.dump(J, open(spot.D + "/j.json", "w")); open(spot.D + "/p.txt", "w").write("".join(f"{p}\t{json.dumps(a)}\n" for p, a in pieces)); spot.add(spot.D + "/j.json", spot.D + "/p.txt"); spot.Run.unseen = lambda s, j: ""; R = spot.Run(); R.gap = 0; return R.A["t"]
def turn(until, t=60, every=None):
    end = time.time() + t
    while not until():
        assert time.time() < end, "too long: " + json.dumps(dict(done=len(R.A["t"].done), S={k: R.A["t"].S[k] for k in ("lease", "bad", "paused")}, I=list(spot.V.I.values())), default=str)[:1500]
        R.round(); every and every(); time.sleep(.15)
J = lambda: R.A["t"]; full = lambda n: lambda: len(J().done) >= n and not spot.V.I
running = lambda: [m for m in J().live() if (m.get("q") or {}).get("begun")]
def check(names):   # the marks
    L = [l[1] for l in spot.table("jobs/t/done.tsv")]; assert sorted(L) == sorted(names), (collections.Counter(L) - collections.Counter(names), set(names) - set(L))
    for n in names:
        o, z = spot.ST.F[f"t/out/{n}" + (".tar.zst" if shutil.which("zstd") else ".tar.gz")]
        if o in Net.B and not shutil.which("zstd"): assert tarfile.open(fileobj=io.BytesIO(Net.B[o])).extractfile("./r.txt").read(len(n)).decode() == n
    assert not spot.V.I and not J().S["lease"] and not J().live()
P = lambda n, **a: [(f"p{i:03d}", a) for i in range(n)]; N = lambda n: [f"p{i:03d}" for i in range(n)]
def plain(): world(P(12)); turn(full(12)); check(N(12)); assert len(spot.V.gone) == 2
def serve(): world(P(10), serve=1, serves=1); turn(full(10)); check(N(10)); L = [float(l[3]) for l in J().done.values()]; assert .1 <= min(L) and sum(L) > .5, L
def boom():   # one piece ends the whole program: the others get done, and it alone is left out
    world([("p000", {}), ("boom", {}), *P(8)[1:]], serve=1, serves=1); turn(lambda: full(8)() and J().S["bad"], 100); check(N(8)); assert list(J().S["bad"]) == ["boom"], J().S["bad"]; print(len(spot.V.gone), "machines")
def dies(): world(P(8, s=1)); turn(running); spot.V.dies(running()[0]["id"]); turn(full(8)); check(N(8)); assert "vanished" in [m["gone"] for m in J().S["m"].values()]
def outbid(): world(P(8, s=1)); turn(running); i = running()[0]["id"]; spot.V.outbid(i); turn(full(8)); check(N(8)); assert i in spot.V.gone and not spot.V.woken
def fallback():   # bids die young: on demand is cheaper then, and chosen
    world(P(8, s=1), cards=1, piece_min=2); spot.V.od = True; [(turn(running), spot.V.outbid(running()[0]["id"]), turn(lambda: not running())) for i in range(2)]; turn(full(8)); check(N(8)); assert [bool(m["bid"]) for m in J().S["m"].values()] [::2] == [True, False]
def lost(): world(P(8, s=1), cards=1, bid_lost=1); turn(running); spot.V.od = True; spot.V.outbid(running()[0]["id"]); turn(full(8)); check(N(8)); assert [bool(m["bid"]) for m in J().S["m"].values()] == [True, False]   # one taken early, and no bid any more
def reads():   # links to files of the store that a job reads in parts
    world(P(6, s=.5), read=["lab/x-"], cards=1); spot.ST.F.update({"lab/x-00.tar": ("aa", 1), "lab/y": ("bb", 1)}); turn(running); f = f"{T}/m{running()[0]['id']}/links.json"; turn(lambda: os.path.exists(f)); assert json.load(open(f)) == {"lab/x-00.tar": U + "aa"}; turn(full(6)); check(N(6))
def cut(): world(P(8, s=1)); turn(running); i = running()[0]["id"]; Shell.cut.add(i); turn(full(8)); check(N(8)); assert i in spot.V.gone
def restart():   # the coordinator falls: anywhere, and also between renting and writing it down
    global R; j = world(P(10, s=.5)); turn(lambda: len(J().done) >= 2); R = spot.Run(); turn(lambda: len(J().done) >= 5); m = running()[0]; f = J().d + "/state.json"; S = spot.read(f); [S["lease"].pop(p) for p in list(S["lease"]) if S["lease"][p]["m"] == m["label"]]; del S["m"][m["label"]]; spot.write(f, S); R = spot.Run(); turn(full(10)); check(N(10)); assert len(spot.V.gone) == 2
def away():   # an hour without the computer at home: the machines go on, keep what they have, and nobody is called silent
    world(P(14, s=.3), ahead_min=600); turn(running); n = len(J().done); spot.V.off = True; t = time.time()
    while time.time() - t < 15: R.round(); time.sleep(.3)
    assert len(J().done) == n; w = sum(len(os.listdir(f"{T}/m{i}/ship")) for i in spot.V.I); assert w >= 8, w; spot.V.off = False; turn(full(14)); check(N(14)); assert len(spot.V.gone) == 2
def away_outbid(): world(P(6, s=.3), cards=1, ahead_min=600); turn(running); m = running()[0]; time.sleep(4); spot.V.outbid(m["id"]); m["heard"] = time.time() - 4000; turn(full(6)); check(N(6)); assert spot.V.woken == [m["id"]] and len(spot.V.gone) == 1
def badhost(): Shell.err = {}; world(P(6)); Shell.err = {0: "net: 3 MB/s, wanted 40", 1: "card: none"}; turn(full(6)); check(N(6)); L = spot.table("hosts.tsv"); assert sorted(l[1] for l in L) == ["0", "1"]; assert not {0, 1} & {o[3]["machine_id"] for o in R.pick(J())}
def hour():   # the limit's second number: the account's other machines and the traffic of the last hour take room too
    world(P(2, s=.4), cards=1); D = spot.D; open(D + "/limit", "w").write("5 1.0"); t = time.time(); I = dict(id=7, label="another's", machine_id=7777, gpu_name="x", verification="", start_date=t, actual_status="running", intended_status="running", dph_total=.6); spot.V.I[7] = I
    for x, z in ((.6, 0), (.1, .7)):   # .6 and a card of .2 to .3 with a quarter for the traffic, not measured yet; then .1, and .7 measured
        I["dph_total"] = x; json.dump([[t - 3000, -z * 3000 / 3600]] if z else [], open(D + "/pace.json", "w")); X = time.time(); x == .6 and open(D + "/limit", "w").write("5 .7"); x == .1 and open(D + "/limit", "w").write("5 .9"); turn(lambda: time.time() - X > 4); assert not J().S["m"], (x, spot.REST)
    open(D + "/limit", "w").write("5 1.6"); turn(lambda: len(J().done) >= 2 and len(spot.V.I) == 1); assert spot.limits() == [5, 1.6] and .79 < spot.REST[0] < .82, spot.REST; spot.V.I.pop(7); spot.REST[0] = 0
def unsent():   # a package that nobody has sent: no machine is rented until it is there
    world(P(3)); b = b"a package"; o = hashlib.sha256(b).hexdigest(); f = spot.D + "/jobs/t/job.json"; J_ = json.load(open(f)); J_["files"] = J_.get("files", []) + [dict(store="pkg/late", sha256=o, size=len(b), to="late")]; spot.write(f, J_); spot.line("looked.tsv", "t", o, "CLEAN", "pkg/late")
    t = time.time(); turn(lambda: time.time() - t > 4); assert not J().S["m"] and "pkg/late" in J().S["lacks"]; Net.B[o] = b; spot.ST.F["pkg/late"] = (o, len(b)); J().S["wait"] = 0; turn(full(3)); check(N(3))
def badpiece(): world(P(5) + [("bad", dict(bad=1))]); turn(lambda: J().S["bad"] and full(5)()); check(N(5)); assert "this piece is bad" in J().S["bad"]["bad"] and 2 <= len(J().S["tries"]["bad"]) <= 3; turn(lambda: any(k.startswith("keep/failed/bad-") for k in J().S["kept"]))   # and what it wrote is here
def first():   # a machine that is still at its first piece when its like have long brought theirs is given back; the others keep theirs
    world([("p000", dict(s=25))] + P(24, s=.4)[1:], cards=3, first_min=.1); turn(lambda: any(m.get("gone") for m in J().S["m"].values()), 40); L = [m["gone"] for m in J().S["m"].values() if m.get("gone")]; assert len(L) == 1 and L[0].startswith("slow: ") and "at its first piece" in L[0], L; turn(full(24), 90); check(N(24))
def mute():   # a machine that cannot send what it made is given back, and its pieces go to another
    world(P(3), cards=1, ahead_min=600, mute_max=.02); Net.deaf = time.time() + 1e6; turn(lambda: any((m.get("gone") or "").startswith("net: it cannot send") for m in J().S["m"].values()), 120); Net.deaf = 0.; turn(full(3), 90); check(N(3))
def keeps(code, n):   # a job of one piece whose program writes into keep/ as `code` says; the n-th time that the store has had time to take what lies there, a sending arrives spoiled
    world(P(1), cards=1, hang_max=99); open(spot.D + "/work.py", "w").write("import os,time,random\nk=os.environ['KEEP']+'/a.bin'; B=random.Random(3).randbytes(2500000); old=time.time()-9e4\n" + code + "\nopen(os.environ['OUT']+'/r.txt','w').write('p000'*50)\n")
    j = J(); L = []; turn(lambda: "keep/a.bin" in j.S["kept"]) if n else None; Net.spoil = {1}; turn(full(1)); assert not Net.spoil and len(j.S["m"]) == 1, j.S["m"]; b = Net.B[j.S["kept"]["keep/a.bin"][0]]; assert len(b) == 2500000 and hashlib.sha256(b).hexdigest() == j.S["kept"]["keep/a.bin"][0]
def resent():   # a big file of keep/ in parts arrives spoiled: it is sent anew, and counts then, though its parts have the same tags as before
    keeps("open(k+'.t','wb').write(B); os.replace(k+'.t',k); time.sleep(5)", 0)
def recopied():   # a file that was sent is copied over itself in place, and is caught half written; then it is there again, whole and with its old date: the half one is forgotten
    keeps("open(k+'.t','wb').write(B); os.utime(k+'.t',(old,old)); os.replace(k+'.t',k); time.sleep(6)\nwith open(k,'r+b') as f: f.truncate(700000); f.flush(); time.sleep(3); f.seek(0); f.write(B)\nos.utime(k,(old,old))", 1)
def begun():   # files of keep/ that are first there empty, and an empty file is in the store already, so that its yes comes at once: that yes is not taken for the whole file. Once with the true programs, once by the words alone
    world(P(1), cards=1, hang_max=99); open(spot.D + "/work.py", "w").write("import os,time,random\nk=os.environ['KEEP']; r=random.Random(3); open(k+'/none','wb').close(); time.sleep(6)\nfor i in range(12):\n    f=open(f'{k}/{i}.bin','wb'); time.sleep(.3+.1*i); f.write(r.randbytes(9000+i)); f.close()\nopen(os.environ['OUT']+'/r.txt','w').write('p000'*50)\n")
    j = J(); turn(full(1), 90); turn(lambda: all(j.S["kept"].get(f"keep/{i}.bin", [0, 0])[1] == 9000 + i for i in range(12)), 30); assert len(j.S["m"]) == 1 and j.S["kept"]["keep/none"][1] == 0
    d = types.SimpleNamespace(S=dict(lease=[], ship={"keep/a": dict(kind="keep", sha256="new", size=3, stamp="3 2")}, bad={}, dropped=[], sent={}, begun={}), J={}, links={}, seq=0, job=None, run={}, save=lambda: 0)
    spotw.Daemon.note(d, dict(ack=["keep/a"], ackof={"keep/a": "old"})); assert "keep/a" in d.S["ship"] and not d.S["sent"]
    spotw.Daemon.note(d, dict(ack=["keep/a"], ackof={"keep/a": "new"})); assert not d.S["ship"] and d.S["sent"] == {"keep/a": "3 2"}
def weak():   # a machine whose processors pack too little goes back before it has done anything, with that as the reason; one that is good enough tells its figure
    j = world(P(4), min_cpu=10**7); turn(lambda: any(m.get("gone") for m in J().S["m"].values())); g = [m["gone"] for m in J().S["m"].values() if m.get("gone")]; assert g[0].startswith("cpu: ") and not J().done, g
    world(P(4), min_cpu=1); turn(full(4)); check(N(4)); assert all(re.search(r"\d+ cores, \d+ MB/s", m["q"]["card"]) for m in J().S["m"].values() if m.get("ready"))
def spoiled(): world(P(4, k=30000)); Net.spoil = {1, 2}; turn(full(4)); check(N(4)); assert not Net.spoil
def shorted(): Net.B["q"] = b"abc" * 99; Net.cut = {1, 2}; assert spotw.ask(U + "q", 0, 297) == Net.B["q"] and not Net.cut   # answers that end too early: asked again, no machine is lost by it
def storeoff(): world(P(4)); spot.ST.off = True; t = time.time(); turn(lambda: time.time() - t > 5); assert not J().done; spot.ST.off = False; turn(full(4)); check(N(4))
def storedeaf():   # the store does not answer us, for longer than a machine may be silent: none is called silent for it
    world(P(6, s=1)); turn(running); spot.ST.deaf = True; t = time.time(); turn(lambda: time.time() - t > 8); assert any(m.get('why') == 'store: timed out' for m in J().S['m'].values()) and not [m for m in J().S['m'].values() if m.get('gone')]
    spot.ST.deaf = False; turn(full(6)); check(N(6)); assert not any('silent' in m['gone'] for m in J().S['m'].values())
def storeslow():   # the store takes 12 s over a call and a minute over a clean-up: the rounds go on, another's death is seen, and all is counted once
    world([(f"p{i:03d}", dict(save=i, s=.3)) for i in range(8)], cards=2, keep_last={"save-": 1}, ahead_min=600); spot.ST.slow = 12; L = []; f = R.round
    def timed(): a = time.time(); f(); L.append(time.time() - a)
    R.round = timed; turn(running); spot.V.dies(running()[0]["id"]); a = time.time(); turn(lambda: any(m.get("gone") for m in J().S["m"].values()), 40); b = time.time() - a; turn(full(8), 120); check(N(8)); assert max(L) < 20 and b < 35, (max(L), b); spot.ST.slow = 0
def bundle():   # the store's list may not be changed for 20 s: the cards work on, far beyond what they hold in advance, a new machine goes on from files that have no name yet, and the machines may go; then all names come in a few changes
    world([(f"p{i:03d}", dict(save=i, s=.2)) for i in range(20)], cards=2, keep_last={"save-": 2}, keep_first=["save-"], ahead_min=.01, piece_min=1); R.every = 3; spot.ST.till = time.time() + 1e6; turn(lambda: J().S["kept"] and running()); a = running()[0]; spot.V.dies(a["id"]); turn(lambda: len(J().S["out"]) == 20 and not spot.V.I)
    assert not J().done and not spot.ST.F and len(J().S["unnamed"]) == 2 and not J().S["ungone"] and not J().todo() and spot.nameless() >= {v["sha"] for v in J().S["out"].values()} and R.want(J()) == 0, J().S["unnamed"]; R.C, j = [], spot.Job("t"); assert len(j.S["out"]) == 20
    os.makedirs(spot.D + "/ask"); spot.write(spot.D + "/ask/1.json", dict(F=[["pkg/x", "0" * 64, 3]], gone=[])); spot.write(spot.D + "/ask/2.json", dict(F=[], gone=["not/there"])); spot.ST.till = 0; turn(full(20)); check(N(20)); assert "pkg/x" in spot.ST.F and spot.ST.n <= 3 and "404" in spot.read(spot.D + "/ask/2.bad")["why"] and os.listdir(spot.D + "/ask") == ["2.bad"], (spot.ST.n, os.listdir(spot.D + "/ask"))
    assert sorted(p for p in spot.ST.F if "/keep/" in p) == ["t/keep/save-0018.bin", "t/keep/save-0019.bin"] and not J().S["unnamed"] and not J().S["out"]
def refusal():   # after a refusal nobody changes the store's list as long as it says; under 150 an hour in all; others leave it to the coordinator, and do it themselves if none runs
    D, spot.D = spot.D, tempfile.mkdtemp(prefix="state-", dir=T); S = REAL(); A = []; X = [(200, b"", {})]; S.call = lambda *a: A.append(a) or X[0]; F = [("a/b", "1" * 64, 5)]
    try:
        S.commit(F, ["c"]); assert len(A) == 1 and b'"a/b"' in A[0][2] and b"deletedFile" in A[0][2] and S.shut() == 0; X[0] = (429, b"slow", {"Retry-After": "3590"}); S.mine = True
        for i in range(3):
            try: S.commit(F); assert 0
            except spot.Shut: pass
        assert len(A) == 2 and 3580 < S.shut() <= 3590; os.remove(spot.D + "/commits.wait"); X[0] = (404, b"no", {})
        try: S.commit(F); assert 0
        except spot.Refused: pass
        open(spot.D + "/commits", "w").write("\n".join(str(time.time() - 60 * i) for i in range(160))); assert S.shut() == 0; open(spot.D + "/commits", "w").write("\n".join(str(time.time() - 10 * i) for i in range(160))); assert 2100 < S.shut() < 2120; os.remove(spot.D + "/commits")
        S.mine = False; X[0] = (200, b"", {}); k = spot.lock(); n = len(A); t = threading.Thread(target=S.commit, args=(F, ["d"])); t.start(); time.sleep(1.5); q = os.listdir(spot.D + "/ask"); assert len(q) == 1 and spot.read(spot.D + "/ask/" + q[0]) == dict(F=[["a/b", "1" * 64, 5]], gone=["d"]) and "1" * 64 in spot.nameless() and len(A) == n; os.remove(spot.D + "/ask/" + q[0]); t.join(5); assert not t.is_alive() and len(A) == n; k.close()
    finally: spot.D = D
def saves():   # of five saves the last two stay; a new machine finds them, and does not send them again
    world([(f"p{i:03d}", dict(save=i, s=1)) for i in range(5)], cards=1, keep_last={"save-": 2}, keep_first=["save-"], ahead_min=1); turn(lambda: len(J().S["kept"]) >= 1); i = running()[0]["id"] if running() else list(spot.V.I)[0]; spot.V.dies(i); turn(lambda: len(J().live()) == 1 and J().live()[0].get("ready")); k = J().live()[0]["id"]; assert [f for f in os.listdir(f"{T}/m{k}/keep") if f.startswith("save-")]; turn(full(5)); check(N(5))
    K = sorted(J().S["kept"]); assert K[-1] == "keep/save-0004.bin" and len(K) == 2 and len(spot.ST.wiped) >= 2, K; assert sorted(p for p in spot.ST.F if "/keep/" in p) == ["t/" + k for k in K]
def pairs():   # a save and its checksum file count as one
    from types import SimpleNamespace as N; K = [f"keep/saves/c-{i:02d}.{e}" for i in range(4) for e in ("nwc", "sha256")]; j = N(J=dict(keep_last={"saves/": 3}), S=dict(kept={k: 1 for k in K[:-2]})); f = lambda new: sorted(R.rotate(j, new)); assert f([]) == [] and f(K[-1:]) == f(K[-2:]) == K[:2], f(K[-1:])
def heir():   # a machine dies in the middle of a piece made of steps: another that was running long before goes on from what the dead one had kept
    world([("p000", dict(slabs=7)), ("p001", dict(s=5))]); turn(lambda: len(J().S["kept"]) >= 2 and len(running()) == 2); K = [k.split("slab-")[1].replace("-", " ") for k in J().S["kept"]]; J().J["cards"] = 1; i = [m for m in running() if "p000" in m["q"]["begun"]][0]; spot.V.dies(i["id"]); turn(full(2)); check(N(2)); M = open(spot.D + "/made.txt").read().split("\n")[:-1]; assert len(set(M)) == 7 and all(M.count(k) == 1 for k in K), (K, M); assert len(J().S["m"]) == 2 and not J().S.get("left")
def anew():   # a worker falls long after its set-up's time and begins anew: the machine stays, and its piece is done there
    world(P(1, s=6), cards=1, setup_max=.08); turn(lambda: running() and time.time() - running()[0]["kit"] > 5.5, 30); m = running()[0]; SH = spot.SH; SH.sh(m, "stop"); SH.sh(m, "start"); turn(full(1), 60); check(N(1)); assert len(J().S["m"]) == 1 and m["gone"] == "done", m["gone"]
def patient():   # how long a silent machine is waited for
    world(P(6, s=30), cards=3, silent_max=1); turn(lambda: len(running()) == 3); a, b, c = running(); f = lambda: R.patience(J(), a); assert f() == 60; b["miss"] = time.time(); assert f() == 900; b["miss"] -= 400; a["q"]["begun"] = dict(p000=2000); assert f() == 500; a["q"]["begun"] = dict(p000=20000); assert f() == 900; [R.end(J(), m, "test") for m in J().live()]
def shut():   # nothing of a closed papyrus on a machine that is not verified: not rented, not dealt to, not given to by hand
    old = spot.CLOSED; spot.CLOSED = re.compile(r"(?<!\d)9876(?!\d)")
    try: shut_()
    finally: spot.CLOSED = old
def shut_():
    bad = lambda *K: [o.update(verification="verified" if o["id"] in K else "unverified") for o in spot.V.O]
    world([("PHerc9876-z1", {}), *P(3)], cards=1, verified=False); bad(5); assert J().J["closed"] and J().J["verified"]; turn(full(4)); assert [m["machine"] for m in J().S["m"].values()] == [5]
    world(P(4, s=1), cards=1, verified=False, piece_min=.01, ahead_min=.01); bad(); assert not J().J["closed"]; turn(running); m = running()[0]; open(spot.D + "/q.txt", "w").write("PHerc9876-a\t{}\n"); spot.add(spot.D + "/j.json", spot.D + "/q.txt"); t = time.time(); turn(lambda: time.time() - t > 6)
    assert J().J["closed"] and "PHerc9876-a" in J().todo() and len(J().done) < 4 and all(x["machine"] == m["machine"] for x in J().S["m"].values()), J().done
    spot.ST.F["keep/p9876/a"] = ("aa", 1); no = ""
    try: spot.give("keep/p9876", m["label"], "root/x")
    except AssertionError as e: no = str(e)
    assert "only goes to verified" in no, no
def twins():   # files of the same bytes given by hand under two names: both arrive (the empty ones above all)
    r = tempfile.mkdtemp(dir=T); b = b"x" * 9; w = types.ModuleType("spotw"); w.__file__ = r + "/spotw.py"; old = os.environ.get("SPOT_ROOT"); os.environ["SPOT_ROOT"] = r
    try: exec(open(spot.H + "/spotw.py", encoding="utf8").read(), w.__dict__)
    finally: os.environ.pop("SPOT_ROOT") if old is None else os.environ.update(SPOT_ROOT=old)
    w.ask = lambda u, i=None, j=None, tries=8: b[i:j]; os.makedirs(r + "/dl"); f = lambda n, z, **k: w.fetch(dict(url="u", sha256=hashlib.sha256(b[:z]).hexdigest(), size=z, to="h/" + n, **k))
    assert [f("p", 0), f("q", 0), f("r", 0), f("q", 0), f("s", 8), f("t", 8)] == [True, True, True, False, True, True]; os.remove(r + "/h/q"); assert not f("q", 0) and sorted(os.listdir(r + "/h")) == ["p", "r", "s", "t"]; [os.remove(f"{r}/h/{n}") for n in "prst"]   # (what a job kept comes back whole, each empty file under its own name; what the job took away does not come again)
    assert [f("a", 0, here=1), f("b", 0, here=1), f("c", 9, here=1), f("d", 9, here=1), f("d", 9, here=1), f("e", 9), f("e", 9)] == [True, True, True, True, False, True, False]; assert {n: os.path.getsize(r + "/h/" + n) for n in os.listdir(r + "/h")} == dict(a=0, b=0, c=9, d=9, e=9)
def lookup():   # a name keeps its address while nobody answers
    spot.V = Vast(); f = spot.ASK; r = spot.socket.getaddrinfo("localhost", 80)
    def no(*a, **k): raise OSError("no answer")
    spot.ASK = no
    try:
        assert spot.socket.getaddrinfo("localhost", 80) == r
        try: spot.socket.getaddrinfo("elsewhere", 80); raise AssertionError("made up an address")
        except OSError: pass
    finally: spot.ASK = f
def bigs():   # a big package comes home in parts, also when its link is spent on the way, and is read there
    world(P(1)); B = spot.BIG; k = spot.ST.link; b = os.urandom(300000); h = hashlib.sha256(b).hexdigest(); Net.B[h] = b; spot.ST.F["pkg/big"] = (h, len(b)); n = []; open(spot.D + "/words.tsv", "w").write("account\tzorblat\n")
    spot.ST.link = lambda p: (n.append(p), k(p) + ("?spent" if len(n) < 3 else ""))[1]; Net.cut |= {1}
    try:
        f = spot.home("pkg/big", h, len(b), part=50000); assert open(f, "rb").read() == b and len(n) == 3, n; os.remove(f)
        Net.drip |= {1}; t = time.time(); f = spot.home("pkg/big", h, len(b), part=100000, late=1); assert open(f, "rb").read() == b and time.time() - t < 10 and not Net.drip; os.remove(f)   # (a slow connection is dropped)
        spot.BIG = 1000; assert spot.look([("pkg/big", h, None)]) == {"pkg/big": "CLEAN"} and spot.looked()[h] == "CLEAN" and not os.path.exists(f)
        try: spot.home("pkg/big", "0" * 64, len(b)); raise RuntimeError("took other bytes")
        except AssertionError: assert not [x for x in os.listdir(spot.D) if x.startswith("look-")]
        import names as nm; L = nm.Look([("account", b"zorblat", b"")]); L.stream("c/0.1", io.BytesIO(bytes([0, 1, 2]) * 700000)); assert not L.F; L.stream("c/0.1", io.BytesIO(bytes(1 << 20) + b"/zorblat/" + bytes(1 << 20))); assert L.F   # (a cube without a letter is passed over fast, a name in one is found)
    finally: spot.BIG = B
def shared():   # the line at home: programs that move much stay under one limit together, and a sending is whole
    import wire; world(P(1)); O = wire.D; wire.D = spot.D
    try:
        open(spot.D + "/wire", "w").write("down 4\nup 2\n"); c = f"import sys; sys.path.insert(0, {H + '/../tools/rent'!r}); import wire; wire.D = {spot.D!r}; [wire.take(100000) for _ in range(20)]"; t = time.time()
        L = [subprocess.Popen([sys.executable, "-c", c]) for _ in range(3)]; assert not any(p.wait() for p in L); t = time.time() - t; assert 1.4 < t < 4, t   # 6 MB at 4 MB/s
        b = os.urandom(1000000); t = time.time(); g = spotw.BODY(b); assert b"".join(iter(lambda: g.read(8192), b"")) == b and .4 < time.time() - t < 1.5
    finally: wire.D = O
def orders():   # two orders in one round: both count
    world(P(8, s=.6)); turn(lambda: len(running()) == 2); m = running()[0]; spot.main(["pause", "t"]); spot.main(["drop", "t", m["label"]]); R.round(); assert J().S["paused"] == "pause" and m["gone"] == "given back by hand"; spot.main(["resume", "t"]); turn(full(8)); check(N(8))
def hang(): world(P(1, s=500) + [], cards=1, hang_max=.03); turn(lambda: J().S["m"] and any(m.get("gone") == "hang" for m in J().S["m"].values()), 40); R.end(J(), J().live()[0], "test") if J().live() else None; assert not J().S["lease"]
def babble():   # .. and one that does nothing, but goes on saying that it waits
    world(P(1), serve=1, serves=1, cards=1, hang_max=.02); f = spot.D + "/work.py"; open(f, "w").write("import time\nwhile True: print('waiting', flush=True); time.sleep(.1)\n"); gone = lambda: [m for m in J().S["m"].values() if m.get("gone") == "hang"]; turn(gone, 60); assert gone()[0]["again"]; J().live() and R.end(J(), J().live()[0], "test"); assert not J().S["lease"]
def stray():   # a piece whose program computes without end on one machine is done on another; one that never ends anywhere is left out
    world(P(11), hang_max=.02); h = spot.SH.talk; spot.SH.talk = lambda m, d: {**h(m, d), 'cpu': 1.}; f = spot.D + "/work.py"; w = open(f).read(); d = spot.D.replace(os.sep, "/"); open(f, "w").write(f"import os\nn = os.environ['PIECE']; k = '{d}/once'\nif n == 'p010' or n == 'p009' and not os.path.exists(k):\n    n == 'p009' and open(k, 'w').close()\n    while True: print('busy', flush=True); sum(range(10 ** 6))\n" + w)
    turn(lambda: J().S["bad"] and full(10)(), 90); check(N(10)); assert list(J().S["bad"]) == ["p010"] and len(set(J().S["tries"]["p010"])) == 2; assert any("eight times" in (m.get("gone") or "") for m in J().S["m"].values())
def renew():   # a mended command reaches the machines at work, also in the middle of a piece
    world(P(40), serve=1, serves=1); turn(lambda: len(J().done) >= 1 and running()); f = spot.D + "/work.py"; open(f, "w").write(SERVE.replace("'w').write(n*50)", "'w').write(n*60)")); q = json.load(open(spot.D + "/j.json")); q["env"] = dict(NEW="1"); json.dump(q, open(spot.D + "/j.json", "w")); time.sleep(1.1); spot.add(spot.D + "/j.json"); turn(full(40)); check(N(40)); assert len(spot.V.gone) == 2
def later():   # .. or only the next machines, if the job says so
    world(P(16, s=.3)); turn(lambda: len(J().done) >= 1 and running()); q = json.load(open(spot.D + "/j.json")); q.update(env=dict(NEW="1"), later=True); json.dump(q, open(spot.D + "/j.json", "w")); time.sleep(1.1); spot.add(spot.D + "/j.json"); turn(full(16)); check(N(16)); assert J().J["later"] and all(m["cmd"] != J().cmd for m in J().S["m"].values())
def order():   # the pieces' file in another order: the machine's next pieces are the new first ones
    world(P(12, s=.5), cards=1, ahead_min=600); turn(lambda: len(J().done) >= 1 and running() and len(J().S["lease"]) > 6); f = J().d + "/pieces.txt"; L = open(f).read().splitlines(); n0 = len(J().done); time.sleep(1.1); open(f, "w").write("\n".join(L[::-1]) + "\n"); turn(full(12)); check(N(12)); d = list(J().done); assert d.index(N(12)[-1]) < n0 + 6 and d[-1] != N(12)[-1], d
def changed():   # the lines of pieces that a machine holds and has not begun are changed: it does them as they stand now
    world(P(8, s=3), cards=1, ahead_min=600); turn(lambda: len(J().done) >= 1 and running() and len(J().S["lease"]) > 4); f = J().d + "/pieces.txt"; t = open(f).read(); time.sleep(1.1); open(f, "w").write(t.replace('"s": 3', '"s": 0.01')); turn(full(8)); check(N(8)); L = [float(l[3]) for l in J().done.values()]; assert L[0] > 3 and max(L[4:]) < 3, L
def linger():   # the first piece is looked at before the others are written down: the machine waits for them
    world(P(1, s=.2), cards=1, linger=30, idle=60); f = J().d + "/pieces.txt"; turn(lambda: len(J().done) == 1); [(R.round(), time.sleep(.2)) for _ in range(6)]; assert len(J().live()) == 1; time.sleep(1.1); L = open(f).read().rstrip("\n")
    with open(f, "w") as g: g.write(f"{L}\n{L.replace('p000', 'p001')}\n")
    turn(lambda: len(J().done) == 2); assert len(J().S["m"]) == 1; J().J["linger"] = 0; turn(full(2)); check(N(2))
def money(): world(P(40, s=.5), dollars=.12); J().S["spent"] = .1; R.round(); assert not spot.V.I; J().J["dollars"] = 50; J().S["wait"] = 0; turn(running); J().S["spent"] = 51; R.round(); R.round(); assert not spot.V.I and not J().S["lease"]
def slow():   # one card takes five times as long as the others: given back, and not rented again for a week
    world(P(30, s=.2), cards=2, ahead_min=.2, piece_min=.05, slow_s=.5); J().left = lambda: 1e5; turn(lambda: len(J().live()) == 2); m = J().live()[0]; o = R.hear
    def hear(j, x, q): [f.update(secs=5.) for f in q["ship"].values() if x is m]; o(j, x, q)
    R.hear = hear; turn(full(30)); check(N(30)); assert m["gone"].startswith("slow"), m["gone"]; assert str(m["machine"]) in [l[1] for l in spot.table("hosts.tsv")]
def fair():   # a price, and a line, that go with the card's speed
    j = world(P(4), gpu=["RTX 5090", "RTX 5070 Ti"], max_per_speed=.43, max_bid=.4, min_net=20); spot.V.offers = lambda J, g, od=False: [dict(id=1000 * len(g) + c, machine_id=1000 * len(g) + c, gpu_name=g, min_bid=c / 100, storage_cost=0, inet_down_cost=.001, dph_base=c / 100) for c in (24, 26, 39, 42)] if od else []
    assert sorted((x[3]["gpu_name"], x[1]) for x in R.pick(j)) == [("RTX 5070 Ti", .24), ("RTX 5090", .24), ("RTX 5090", .26), ("RTX 5090", .39)]; j.J["max_per_speed"] = 99; assert len(R.pick(j)) == 6; assert [spot.pace_net(j.J, g) for g in j.J["gpu"]] == [34, 20]
def end(): world(P(40, s=.5)); turn(running); J().end = time.time() - 1; R.round(); R.round(); assert not spot.V.I
def rooms():   # what the store may hold, in steps of time
    f = spot.D + "/room"; iso = lambda h: time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(time.time() + 3600 * h)); w = lambda t: (open(f, "w").write(t), spot.room() / 1e9)[1]
    assert (w("50"), w(f"70 {iso(2)} 60 {iso(9)}"), w(f"70 {iso(-2)} 60 {iso(9)}"), w(f"70 {iso(-9)} 60 {iso(-2)}")) == (50, 70, 60, 200); os.remove(f); assert spot.room() == 200e9
def relist():   # a job's file and list written anew: the limits that they do not name stay, and the list is theirs, line for line
    world(P(6, s=.3), cards=1, setup_max=77); q = spot.read(spot.D + "/j.json"); q.pop("setup_max"); json.dump(q, open(spot.D + "/k.json", "w")); spot.add(spot.D + "/k.json"); assert spot.read(J().d + "/job.json")["setup_max"] == 77
    open(spot.D + "/q.txt", "w").write('p004\t{"s": 0.1}\np001\t{"s": 0.3}\np009\t{}\n'); spot.relist("t", spot.D + "/q.txt"); assert open(J().d + "/pieces.txt").read() == open(spot.D + "/q.txt").read(); time.sleep(1.1); turn(full(3)); assert set(J().done) == {"p004", "p001", "p009"} and list(J().done)[0] == "p004", list(J().done)
def gates():   # a command says which pieces may enter a job's list: by hand, as a new list, and for all jobs of a group
    g = spot.D + "/gate.py"; world(P(2), cards=1); g = spot.D.replace(os.sep, "/") + "/gate.py"; open(g, "w").write("import sys\nL = sys.stdin.read().split('\\n')[:-1]\nprint(sys.argv[1], len(L))\nsys.exit(any('bad' in l for l in L))\n"); f = J().d + "/pieces.txt"; was = open(f).read()
    def tries(t, how):
        open(spot.D + "/q.txt", "w").write(t)
        try: how(); return True
        except SystemExit as e: assert "gate refuses" in str(e) and "t 1" in str(e), e; return False
    lst = lambda: spot.relist("t", spot.D + "/q.txt"); more = lambda: spot.add(spot.D + "/j.json", spot.D + "/q.txt")
    assert tries(was + "p7\t{\"bad\": 0}\n", lst); spot.write(J().d + "/job.json", {**spot.read(J().d + "/job.json"), "gate": [PY, g]}); assert not tries(was + "p8\t{\"bad\": 0}\n", lst) and not tries("p8\t{\"bad\": 0}\n", more) and "p8" not in open(f).read()
    assert tries(was + "p7\t{\"bad\": 0}\np9\t{}\n", lst) and tries("p6\t{}\n", more) and "p6" in open(f).read()   # (a line that stands there already is not judged again)
    q = spot.read(J().d + "/job.json"); q.pop("gate"); spot.write(J().d + "/job.json", {**q, "group": "read"}); spot.rentset.C["gate"] = {"read": [PY, g]}
    try: assert not tries(was + "p8\t{\"bad\": 0}\n", lst)
    finally: spot.rentset.C.pop("gate")
    for m in J().live(): R.end(J(), m, "test")
def takes(): world(P(9, s=.7), cards=1, ahead_min=600); turn(running); J().J["cards"] = 2; J().left = lambda: 1e5; turn(full(9)); check(N(9)); assert len({l[2] for l in J().done.values()}) == 2
def group(): world(P(6, s=.5), cards=3, group="x", group_cards=1); turn(full(6)); check(N(6)); assert len(J().S["m"]) == 1   # one machine at a time for all jobs of a group
def purse():   # two jobs with one purse: what one has spent is gone for the other
    world(P(2, s=.3), cards=1, group="x", group_dollars=3); D = spot.D; q = {**spot.read(D + "/j.json"), "name": "u"}; json.dump(q, open(D + "/k.json", "w")); J().S["spent"] = 2.95; J().save(); spot.add(D + "/k.json", D + "/p.txt"); t = time.time(); turn(lambda: time.time() - t > 4 and "u" in R.A); assert not J().S["m"] and not R.A["u"].S["m"]
    J().S["spent"] = 1; [x.S.update(wait=0) for x in R.A.values()]; assert abs(R.money(R.A["u"]) - 2) < .01; turn(lambda: all(len(R.A[n].done) == 2 for n in "tu"))
def line():   # room for one card, and two jobs that ask in the same round
    world(P(2, s=.4), cards=1); D = spot.D; l = spot.limit; spot.limit = lambda: .3; q = {**spot.read(D + "/j.json"), "name": "u"}; json.dump(q, open(D + "/k.json", "w")); spot.add(D + "/k.json", D + "/p.txt"); X = []
    try: turn(lambda: all(n in R.A and len(R.A[n].done) == 2 for n in "tu"), 90, lambda: X.append(len(spot.V.I))); assert max(X) == 1, X
    finally: spot.limit = l
def rank():   # one card for three jobs: by their ranks, not by their names; and who finds nothing to rent holds up nobody
    world(P(2, s=.4), cards=1, rank=5); D = spot.D; l = [spot.limit]; spot.limit = lambda: .3
    try:
        for n, k, b in (("a", 9, .6), ("z", 1, .6), ("b", 0, .01)): q = {**spot.read(D + "/j.json"), "name": n, "rank": k, "max_bid": b}; json.dump(q, open(D + "/k.json", "w")); spot.add(D + "/k.json", D + "/p.txt")
        turn(lambda: all(n in R.A and len(R.A[n].done) == 2 for n in "zta"), 90); w = lambda n: min(m["rent"] for m in R.A[n].S["m"].values()); assert w("z") < w("t") < w("a") and not R.A["b"].S["m"], [w(n) for n in "zta"]; assert R.A["a"].S["behind"] == ""
    finally: spot.limit = l[0]
def crowd():   # five cards at once from one list of offers, each on another machine, and no more than the hour's limit has room for
    world(P(40, s=.5), n=8, cards=7, at_once=5); l = spot.limit; w = spot.Run.want; spot.limit = lambda: 5 * .41 + .05; spot.Run.want = lambda s, j: min(j.J["cards"], sum(p not in j.done for p in j.P))
    try: turn(lambda: J().S["m"], 30); M = J().S["m"].values(); c = sum(m["dph"] for m in M); assert 1 < len(M) <= 5 and len({m["machine"] for m in M}) == len(M) and c <= spot.limit(), (len(M), c); turn(full(40), 150)
    finally: spot.limit = l; spot.Run.want = w
def inkfirst():   # a reading that has one card waits with its second until a job of a later rank, which has none, has its own
    world(P(16, s=2), cards=2, rank=1, group="read"); D = spot.D; l = spot.limit; X = [.3]; spot.limit = lambda: X[0]; f = spot.Run.want; spot.Run.want = lambda s, j: min(j.J["cards"], sum(p not in j.done for p in j.P))   # (short pieces alone would ask for one card)
    try:
        turn(running, 40); q = {**spot.read(D + "/j.json"), "name": "z", "rank": 9, "cards": 1, "group": "ink"}; json.dump(q, open(D + "/k.json", "w")); spot.add(D + "/k.json", D + "/p.txt")
        turn(lambda: "z" in R.A and J().S.get("behind") == "z", 40); assert len(J().S["m"]) == 1; X[0] = .9
        turn(lambda: len(J().done) == 16 and len(R.A["z"].done) == 16, 150); w = sorted(m["rent"] for m in J().S["m"].values()); assert len(w) > 1 and w[0] < min(m["rent"] for m in R.A["z"].S["m"].values()) < w[1]
    finally: spot.limit = l; spot.Run.want = f
def firstlook():   # but the second card of a first look (a reading of two pieces) goes before such a job
    world(P(2, s=25), cards=2, rank=1, group="read"); D = spot.D; l = spot.limit; X = [.3]; spot.limit = lambda: X[0]; f = spot.Run.want; spot.Run.want = lambda s, j: min(j.J["cards"], sum(p not in j.done for p in j.P))
    try:
        turn(running, 40); q = {**spot.read(D + "/j.json"), "name": "z", "rank": 9, "cards": 1, "group": "ink"}; json.dump(q, open(D + "/k.json", "w")); spot.add(D + "/k.json", D + "/p.txt")
        turn(lambda: "z" in R.A and R.A["z"].S.get("behind") == "t", 40); assert len(J().S["m"]) == 1; X[0] = .9
        turn(lambda: len(J().done) == 2 and len(R.A["z"].done) == 2, 150); w = sorted(m["rent"] for m in J().S["m"].values()); assert len(w) == 2 and w[1] < min(m["rent"] for m in R.A["z"].S["m"].values())
    finally: spot.limit = l; spot.Run.want = f
def passes():   # what is left of the hour is too little for the first in line: the next one whose card fits goes; and when there is room for the first, it goes before the others
    world(P(2, s=3), cards=1, rank=5); D = spot.D; l = spot.limit; X = [.3]; spot.limit = lambda: X[0]; hold, spot.HOLD = spot.HOLD, 0; f = spot.V.offers; spot.V.offers = lambda J, g, od=False: [{**o, "min_bid": o["min_bid"] + .15 * (J["name"] == "z")} for o in f(J, g, od)]
    try:
        for n, k, c in (("z", 1, 1), ("b", 9, 1)): q = {**spot.read(D + "/j.json"), "name": n, "rank": k, "cards": c}; json.dump(q, open(D + "/k.json", "w")); spot.add(D + "/k.json", D + "/p.txt")
        turn(lambda: J().S["m"], 30); assert not R.A["z"].S["m"] and R.A["z"].S["over"] > .3 and not R.A["b"].S["m"], (R.A["z"].S, R.A["b"].S); X[0] = .45
        turn(lambda: all(n in R.A and len(R.A[n].done) == 2 for n in "ztb"), 120); w = lambda n: min(m["rent"] for m in R.A[n].S["m"].values()); assert w("t") < w("z") < w("b"), [w(n) for n in "tzb"]
    finally: spot.limit = l; spot.HOLD = hold
def byhand():   # an owner takes a file of keep/ out of the store and puts another there: the next machine starts all the same, and brings what lies there now
    world(P(1, s=.3, slabs=2), cards=1); turn(full(1)); K = J().S["kept"]; assert len(K) == 2; a = sorted(K)[0]; Net.B.pop(spot.ST.F.pop("t/" + a)[0]); b = b"mended"; o = hashlib.sha256(b).hexdigest(); Net.B[o] = b; spot.ST.F["t/keep/part.tar"] = (o, 6); J().S["from"] = {}
    open(J().d + "/pieces.txt", "a").write('p777\t{"s": 1}\n'); [R.end(J(), m, "test") for m in J().live()]; turn(lambda: "p777" in J().done, 60); assert a not in J().S["kept"] and J().S["kept"]["keep/part.tar"] == [o, 6]; assert any(os.path.exists(f"{T}/{d}/keep/part.tar") for d in os.listdir(T)), os.listdir(T)
def holds():   # the first in line is too dear for what is left of the hour: for a while no other takes the room, and when there is enough it goes first
    world(P(2, s=.5), cards=0, rank=5); D = spot.D; l = spot.limit; X = [.3]; spot.limit = lambda: X[0]; f = spot.V.offers; spot.V.offers = lambda J, g, od=False: [{**o, "min_bid": o["min_bid"] + .15 * (J["name"] == "z")} for o in f(J, g, od)]
    try:
        q = {**spot.read(D + "/j.json"), "name": "z", "rank": 1, "cards": 1}; json.dump(q, open(D + "/k.json", "w")); spot.add(D + "/k.json", D + "/p.txt"); turn(lambda: "z" in R.A and R.A["z"].S.get("short"), 30); q = json.load(open(J().d + "/job.json")); q["cards"] = 1; json.dump(q, open(J().d + "/job.json", "w")); t = time.time()
        turn(lambda: time.time() - t > 8); assert not J().S["m"] and J().S["behind"] == "z", J().S; X[0] = .45; turn(lambda: all(len(R.A[n].done) == 2 for n in "zt"), 90); w = lambda n: min(m["rent"] for m in R.A[n].S["m"].values()); assert w("z") < w("t") and not R.A["z"].S["short"]
    finally: spot.limit = l
def guest():   # beside another's work: only keep/ goes home, and it is never touched
    world(P(1), cards=0); open(J().d + "/order", "w").write("guest other 1.2.3.4 22"); R.round(); r = f"{T}/mother"; turn(lambda: os.path.exists(r + "/keep")); os.makedirs(r + "/keep/S/home"); open(r + "/keep/S/home/K.x", "w").write("votes"); turn(lambda: "keep/S/home/K.x" in J().S["kept"]); assert os.path.exists(r + "/keep/S/home/K.x") and not spot.V.gone; spot.V.halt("other")
def chaos():   # forty pieces while everything goes wrong, by a fixed seed
    global R; r = random.Random(5); world(P(40, s=.4), n=60, cards=3, ahead_min=2, piece_min=.3); J().left = lambda: 1e5; t = [time.time() + 4]; ev = []
    def evil():
        global R
        if time.time() < t[0] or len(ev) >= 14: return
        t[0] = time.time() + r.uniform(.5, 2.5); I = [i for i, v in spot.V.I.items() if v["actual_status"] == "running"]; e = r.choice(["dies", "outbid", "cut", "restart", "spoil", "off"]); ev.append(e)
        if e in ("dies", "outbid") and I: getattr(spot.V, e)(r.choice(I))
        elif e == "cut" and I: Shell.cut.add(r.choice(I))
        elif e == "restart": R = spot.Run(); J().left = lambda: 1e5
        elif e == "spoil": Net.spoil.add(1)
        elif e == "off": spot.V.off = True; R.round(); time.sleep(1); R.round(); spot.V.off = False
    turn(full(40), 240, evil); Net.spoil = set(); check(N(40)); print("   ", collections.Counter(ev), len(J().S["m"]), "machines")
def drop():   # one is given back by hand, and nothing is lost
    world(P(8, s=1)); turn(running); m = running()[0]; open(J().d + "/order", "w").write("drop " + m["label"]); turn(full(8)); check(N(8)); assert m["id"] in spot.V.gone and J().S["m"][m["label"]]["gone"] == "given back by hand" and not J().S["paused"]
def names():   # a package with our name in it goes nowhere, washed it does
    import tarfile, gzip
    def tar(own, **F):
        o = io.BytesIO()
        with tarfile.open(fileobj=o, mode="w:gz") as g:
            for n, b in F.items(): i = tarfile.TarInfo(n); i.size = len(b); i.uname = own; g.addfile(i, io.BytesIO(b))
        return o.getvalue()
    K = "hf_" + "aB3" * 12; home = b"open('C:/Users/zorblat/x') "; bad = tar("", a=home, b=b"\0\1/home/zorblat/lib\0"); P0 = os.environ.get("SPOT")
    world(P(3)); spot.Run.unseen = SEEN; D = spot.D; me = os.path.basename(os.path.expanduser("~")); open(D + "/words.tsv", "w").write(f"account\tzorblat\nfirst name\tzorb\tuploads/\nstore\tzorblat/box\nfree\t{me}\n")
    def put(p, b): h = hashlib.sha256(b).hexdigest(); Net.B[h] = b; spot.ST.F[p] = (h, len(b)); return dict(store=p, sha256=h, size=len(b), to="x/" + p)
    q = json.load(open(D + "/j.json"))
    def job(b): q["files"] = [put("pkg/a.tgz", b)]; json.dump(q, open(D + "/j.json", "w")); time.sleep(1.1); spot.add(D + "/j.json"); J().S["wait"] = 0
    job(bad); t = time.time()
    while "pkg/a.tgz" not in " ".join(l[3] for l in spot.table("looked.tsv")) and time.time() - t < 20: R.round(); time.sleep(.2)
    J().S["wait"] = 0; R.round(); assert not spot.V.I and "account" in spot.looked()[q["files"][0]["sha256"]], spot.looked()
    for own, b, w in (("zorblat", b"x", "owner"), ("", b"see CLAUDE.md", "CLAUDE"), ("", K.encode(), "a key"), ("", b"x@y.org", "mail"), ("", b"a Zorb", "first name"), ("", b"/home/bob/z", "home bob"), ("", tar("", c=home), "account")): f = D + "/u.tgz"; open(f, "wb").write(tar(own, a=b)); g = spot.names([(f, f)])[f]; assert w in g, (w, g)
    for n, b, w in (("f/ct.zarr/7.1.6", b"gg zorblat gg " + K.encode(), "CLEAN"), ("f/ct.zarr/0/7/1/6", b"gg zorblat gg", "CLEAN"), ("f/ct.zarr/7.1.6", b"/zorblat", "account"), ("f/ct.zarr/7.1.6", b"gg zorblat/box", "store"), ("f/ct.zarr/a.txt", K.encode(), "a key"), ("f/7.1.6", b"gg zorblat gg", "account")): f = D + "/u.tgz"; open(f, "wb").write(tar("", **{n: b})); g = spot.names([(f, f)])[f]; assert w in g, (n, w, g)   # (letters by chance in a cube of a scan)
    f = D + "/u.tgz"; open(f, "wb").write(tar("", a=b"uploads/zorb /home/runner/ $D/home/up")); g = spot.names([(f, f)])[f]; assert g == "CLEAN", g
    open(f, "wb").write(tar("zorblat", a=home, b=b"\0\1/home/zorblat/lib /home/zorb/z\0", n=tar("zorblat", c=home), **{"CLAUDE.md": b"."})); g = D + "/c.tgz"; w = spot.names([], "--clean", g, f)[g]; assert w == "CLEAN", w
    with tarfile.open(g) as z: assert z.getnames() == ["a", "b", "n"] and z.extractfile("a").read() == b"open('~/x') " and z.extractfile("b").read() == b"\0\1/home/xxxxxxx/lib /home/xxxx/z\0" and b"zorblat" not in gzip.decompress(z.extractfile("n").read())
    L = b"PRIVATE: nothing of this file leaves this re" + b"po."; row = b"ink\tPHerc9\t2\t9.3\t1\t2\t3\t4\t5\t6\t0\t%s\n"; F = {"m/docs/a.md": b"x", "m/n.txt": L, "m/ink/private/a.py": b"x", "m/data/heldout-ink.tsv": b"not_for\t" + b"x\t" * 10 + b"why\n" + row % b"looked at", "m/data/holdout-9.tsv": b"# columns 4 and 8 of our strip (map columns 1 to 2)\n1\t2\n"}
    for n, b in F.items(): open(f, "wb").write(tar("", **{n: b})); w = spot.names([(f, f)])[f]; assert w != "CLEAN", n   # (private although it names nobody)
    open(f, "wb").write(tar("", a=b"x", **F, **{"nwc/docs/a.md": b"x", "v/lib/python3/site-packages/q/docs/a.md": b"x"})); w = spot.names([], "--clean", g, f)[g]; assert w == "CLEAN", w
    with tarfile.open(g) as z: assert z.getnames() == ["a", "m/data/heldout-ink.tsv", "m/data/holdout-9.tsv", "nwc/docs/a.md", "v/lib/python3/site-packages/q/docs/a.md"] and z.extractfile("m/data/heldout-ink.tsv").read().endswith(row % b"") and z.extractfile("m/data/holdout-9.tsv").read().endswith(b"\n1\t2\n")
    open(f, "wb").write(tar("zorblat", a=home, b=b"\0\1/home/zorblat/lib /home/zorb/z\0", n=tar("zorblat", c=home), **{"CLAUDE.md": b"."})); w = spot.names([], "--clean", g, f)[g]; assert w == "CLEAN", w
    spot.SH.run = lambda m, c, data, t: (lambda r: (r.returncode, r.stdout.replace(b"\r", b"")))(subprocess.run([sys.executable, "-c", c.split("'", 1)[1].rpartition("'")[0].replace("/dev/null", "nul" if os.name == "nt" else "/dev/null")], input=data, stdout=subprocess.PIPE))   # (looked at on a machine: what only our own words find is found at home)
    for k, F, w in ((1, dict(a=b"by zorblat"), "account"), (2, dict(zorblat=b"\0"), "account"), (3, dict(a=K.encode()), "a key"), (5, dict(big=b"12 /x/zorblat/34\n" * (1 << 17)), "account"), (4, dict(a=b"well", ct=bytes(range(1, 256)) * 400, **{"n.i8": b"QRST" * (1 << 19)}, big=b"x" * (1 << 21)), "CLEAN")): q["files"] = [put(f"pkg/{k}.tgz", tar("", **F))]; p = (f"pkg/{k}.tgz", q["files"][0]["sha256"], None); r = spot.look([p], dict(label="there"))[p[0]]; assert w in r and (w == "CLEAN") == (spot.looked()[p[1]] == "CLEAN"), (w, r)
    assert "1 texts over 1 MB by their different words" in spot.table("looked.tsv")[-1][3]; job(open(g, "rb").read()); turn(full(3)); check(N(3)); assert not J().S["unseen"]
ALL = [names, shut, twins, lookup, bigs, shared, fair, rooms, plain, pairs, drop, serve, boom, dies, outbid, fallback, cut, restart, away, away_outbid, badhost, unsent, hour, badpiece, mute, spoiled, resent, recopied, begun, shorted, weak, inkfirst, firstlook, storeoff, storedeaf, storeslow, bundle, refusal, saves, heir, anew, patient, orders, hang, babble, stray, gates, slow, first, renew, later, order, changed, linger, money, end, takes, relist, group, purse, line, rank, crowd, passes, holds, byhand, guest, lost, reads, chaos]
if __name__ == "__main__":
    os.makedirs(spot.D, exist_ok=True); MINE = open(T + "/test.pid", "w+b"); hold(MINE); left(False); say = spot.say; bad = 0
    for f in ALL:
        if sys.argv[1:] and f.__name__ not in sys.argv[1:]: continue
        L = []; spot.say = lambda *a: L.append(" ".join(map(str, a))); t = time.time()
        try: f(); assert not [l for l in L if l.startswith("fault")], [l for l in L if l.startswith("fault")]; print(f"ok   {f.__name__} {time.time() - t:.0f} s", flush=True)
        except Exception as e: bad += 1; print(f"BAD  {f.__name__}: {type(e).__name__} {e}\n     " + "\n     ".join(L[-25:]), flush=True)
        for i in list(getattr(spot.V, "I", ())): spot.V.off = False; spot.V.destroy(i)
    MINE.close(); n = left(True); n and print(n, "processes of the tests were still there, ended"); time.sleep(.5); shutil.rmtree(T, ignore_errors=True); sys.exit(bad and 1)
