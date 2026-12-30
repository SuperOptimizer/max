"""spot.py: jobs in pieces on interruptible vast.ai cards that may die at any moment (docs/rent.md). State in $SPOT (~/win/spot), so that it can be stopped and begun again at will; what is yours alone (the store's name, where the keys lie, limits) stands there in settings.json: rentset.py.
  spot.py add JOB.json [PIECES.txt]   a new job, or its description changed, or more pieces (a line each: NAME [json for the command [weight]]; their order counts, also for what a machine holds and has not begun)
  spot.py take JOB PATTERN            pieces whose names hold PATTERN (a regular expression) go off the list; a machine drops those it has not begun (kept in taken.txt)
  spot.py run [MINUTES]               the coordinator: rents, gives out, fetches, replaces, gives back. One at a time (a lock); the same command after a restart finds everything again
  spot.py show [all | JOB ..]         the open jobs (or all, or these): pieces, pace, dollars, deaths, time left; the machines
  spot.py pause|resume|stop JOB       pause: no new pieces, no new machines; stop: its machines are given back at once
  spot.py list JOB PIECES.txt         this file is the job's list from now on: its order, changed lines, new pieces, and those that are no longer in it are off
  spot.py again JOB                   what failed and was left out is tried anew (after its cause was mended)
  spot.py drop JOB LABEL              one machine is given back; its pieces go to the others
  spot.py guest JOB LABEL HOST PORT   a machine rented by someone else, with work of its own: only what lies in its keep/ folder is sent home; it is never stopped or destroyed from here
  spot.py offers JOB                  what the job would rent now, by the price of an hour's work
  spot.py look [on=MACHINE] JOB|FILE|PREFIX..       does a package tell whose it is (names, home folders, mail addresses, keys, a tar's owner)? names.py; no machine gets a file of the store that has not passed (looked.tsv). For a file sent by other ways: code 1 means it must not go. on=: files of the store over 300 MB are read there, not over the line at home. Our own words go to no machine: the names and the texts come home (of those over 1 MB the different words) and are looked at with them here, and only then is it CLEAN
  spot.py put FILE PATH [clean]       a file from here into the private store, if it passes; clean: a tar is first written anew without names and owners
  spot.py up MACHINE FILE PATH [..]   a file, or more of them, or a folder (FILE ends with /) as ONE change of the store's list, which takes few in an hour: from one of our machines, or from HOST:PORT if it is yours (named without its first slash, or Git Bash changes it) into the private store, by a signed link; never through the line at home
  spot.py give PREFIX MACHINE FOLDER  the other way: what lies below PREFIX in the store goes straight to one of our machines or to HOST:PORT, into FOLDER, checked by its hash; the links go over ssh's stdin and are seen nowhere
  spot.py store [GB [UNTIL ..]]         what lies in the private store, by job, and how old; what no job needs any more is marked. GB: how much it may hold (200 without), until 2027-01-31T12:00Z, say, then the next GB and UNTIL if there are more; over that, results wait on the machines
  spot.py clean [HOURS]               objects in the store that no path names any more (a clean-up that failed) and that are older than HOURS (24) are taken out for good
  spot.py links PREFIX                what lies below PREFIX in the store, as JSON: path, sha256, size and a link good for one hour (for a machine's stdin, not for a log)
  spot.py moved JOB URL               results of JOB that lie at URL/NAME by now, the same bytes (size, and a look at three places): taken out of the private store
  spot.py pace                        what an hour costs now: all machines of the account, and the traffic since a call in the last two hours
  spot.py costs                       what every machine cost by vast's own bill, and what an hour of work cost with all that was lost
A machine gets spotw.py, the job's description and links that open one file for one hour; never a key, a token or a password. Keys are read here and never printed."""
import base64, collections, concurrent.futures as cf, datetime, gzip, hashlib, http.client, io, json, math, os, re, shutil, socket, statistics, subprocess, sys, tarfile, threading, time, urllib.error, urllib.parse, urllib.request, zlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import rentset, spotw, wire; spotw.BODY = wire.body; D = rentset.D; PRE = rentset.C["label"]; now = time.time; MU = threading.RLock()
ASK, KNOWN = socket.getaddrinfo, {}
def known(*a, **k):   # a name that cannot be looked up just now has the address it had before (a line at home can lose its lookups for seconds at a time, all night)
    q = repr((a, k))
    try: KNOWN[q] = ASK(*a, **k)
    except OSError:
        if q not in KNOWN: raise
    return KNOWN[q]
socket.getaddrinfo = known
SPEED = {"RTX 5090": 1, "RTX 4090": .82, "RTX 5080": .69, "RTX 5070 Ti": .59, "RTX 4070S Ti": .54, "RTX 4080S": .54, "RTX 4080": .52, "RTX 3090 Ti": .42, "RTX 3090": .38, "RTX 5060 Ti": .31}   # a WSM tile against a 5090's .073 s, measured (4080S, 4080, 3090 Ti reckoned); for nets of 2D convolutions the 40 and 30 series are slower: docs/rent.md
OLD = re.compile(r"E[357]-\d+[A-Z]*( 0| v2)?$|\b[XELW][35][4-6]\d\d\b|i[357]-[23]\d{3}\D*$|Opteron|\bFX\b|Phenom")   # processors without AVX2: our programs die on them (SIGILL)
DEF = dict(gpu=["RTX 5090"], bid_lost=99, read=[], not_in=[], cpu="", most={}, speed={}, vram=15, image="ubuntu:24.04", ram=48, cores=12, disk=60, cards=1, dollars=1.0, max_bid=.35, max_per_speed=99, over=1.1, bids=True, bid_under=.75, start_min=2.5, rel=.95, verified=True, max_traffic=.008, gb_hour=0, min_net=40, piece_min=8, ahead_min=75, boot_max=6, setup_max=10, silent_max=3.5, hang_max=8, first_min=25, mute_max=15, slow=.55, slow_s=20, files=[], keep_last={}, keep_first=[], price_max=99, group="", group_cards=99, group_dollars=0, later=False, linger=0, rank=0, whole=1, at_once=1); DEF.update(rentset.C["defaults"])
def pace_net(J, g): v = {**SPEED, **J["speed"]}; return round(J["min_net"] * v.get(g, 1) / min((v.get(x, 1) for x in J["gpu"]), default=1))   # MB/s: min_net is for the slowest of the job's kinds, a card twice as fast must have twice the line
HOLD = 2400   # so many seconds a job whose card does not fit into the hour keeps the cheaper ones behind it from taking the room
PROBE = dict(url="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/c/10/11/33", size=325166129)
WATCH = r"""[ -f /root/deadline ] || echo DEADLINE > /root/deadline
env | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' > /root/.self; chmod 600 /root/.self
cat > /root/watch.sh <<'W'
#!/bin/bash
# destroys this machine once /root/deadline is past, with its own key, which opens nothing else; tried every minute
. /root/.self
while :; do
  d=$(cat /root/deadline 2>/dev/null); case $d in ''|*[!0-9]*) d=0;; esac
  if [ "$(date +%s)" -ge "$d" ]; then
    if command -v curl > /dev/null; then curl -s -X DELETE -H "Authorization: Bearer $CONTAINER_API_KEY" "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"
    else python3 -c "import os,urllib.request as u; u.urlopen(u.Request('https://console.vast.ai/api/v0/instances/$CONTAINER_ID/',method='DELETE',headers={'Authorization':'Bearer $CONTAINER_API_KEY'}))"; fi
  fi
  sleep 60
done
W
chmod +x /root/watch.sh; pgrep -f /root/watch.sh > /dev/null || nohup setsid /root/watch.sh > /dev/null 2>&1 &
command -v python3 > /dev/null && command -v zstd > /dev/null && command -v curl > /dev/null || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends python3 zstd curl ca-certificates procps; } > /root/apt.log 2>&1
"""
def write(f, o):
    with open(f + ".t", "w") as g: json.dump(o, g, indent=1); g.flush(); os.fsync(g.fileno())
    for i in range(50):
        try: return os.replace(f + ".t", f)
        except PermissionError: time.sleep(.02)
def read(f, d=None):
    try:
        with open(f) as g: return json.load(g)
    except (OSError, ValueError): return d
def line(f, *a):   # a line more in one of the tables, whole or not at all
    with MU, open(os.path.join(D, f), "a", encoding="utf8") as g: g.write("\t".join(str(x).replace("\t", " ").replace("\n", " ") for x in a) + "\n"); g.flush(); os.fsync(g.fileno())
def table(f):
    try:
        with open(os.path.join(D, f), encoding="utf8") as g: return [l.rstrip("\n").split("\t") for l in g if l.endswith("\n")]
    except OSError: return []
def say(*a): t = time.strftime("%dT%H:%M:%S", time.gmtime()); print(t, *a, flush=True); line("events.tsv", t, " ".join(map(str, a)))

LINE, LL = [0, 0], threading.Lock()   # bytes through the line at home by this program: down, up
def through(down, up):
    with LL: LINE[0] += down; LINE[1] += up
def plain(r): b = r.read(); through(len(b) + 1500, 1200); return gzip.decompress(b) if (r.headers.get("Content-Encoding") or "") == "gzip" else b   # (vast's list of 30 machines is 138 KB and 17 packed, and is asked for all day)
class Vast:
    """vast.ai: offers, rent, list, destroy, bill. Errors are OSError; the key never stands in one"""
    def api(s, m, p, b=None):
        k = rentset.key("vast_key")
        for t in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request("https://console.vast.ai/api/v0/" + p, method=m, data=None if b is None else json.dumps(b).encode(), headers={"Authorization": "Bearer " + k, "Content-Type": "application/json", "Accept": "application/json", "Accept-Encoding": "gzip"}), timeout=40) as r: return json.loads(plain(r))
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and t < 3: time.sleep(3 + 4 * t); continue
                raise OSError(f"vast {m} {p.split('?')[0]}: {e.code} {e.read().decode(errors='replace')[:200]}") from None
    def list(s): return [i for i in s.api("GET", "instances/")["instances"]]
    def offers(s, J, gpu, od=False):
        q = dict(gpu_name={"eq": gpu}, num_gpus={"in": J["whole"] if isinstance(J["whole"], list) else [J["whole"]]}, rentable={"eq": True}, rented={"eq": False}, cpu_ram={"gte": J["ram"] * 1000}, cpu_cores_effective={"gte": J["cores"]}, gpu_ram={"gte": J["vram"] * 1000}, disk_space={"gte": J["disk"]}, reliability2={"gte": J["rel"]}, cuda_max_good={"gte": 12.8},
                 inet_down_cost={"lte": J["max_traffic"]}, inet_up_cost={"lte": 1.5 * J["max_traffic"]}, inet_down={"gte": pace_net(J, gpu) * 6}, type="on-demand" if od else "bid", allocated_storage=J["disk"], order=[["dph_total", "asc"]], limit=60)
        if J["verified"]: q["verified"] = {"eq": True}
        return s.api("POST", "bundles/", q)["offers"]
    def stands(s, mid):   # what one card of this machine costs now: the lowest bid, and on demand
        out = []
        for t, k in (("bid", "min_bid"), ("on-demand", "dph_base")): O = s.api("POST", "bundles/", dict(machine_id={"eq": mid}, num_gpus={"eq": 1}, type=t, allocated_storage=20, limit=20, rentable={"in": [True, False]}, rented={"in": [True, False]}))["offers"]; out.append(round(min((o[k] for o in O), default=0), 3))
        return out
    def rent(s, o, J, label, bid, dead):
        b = dict(client_id="me", image=J["image"], disk=float(J["disk"]), label=label, runtype="ssh_direc ssh_proxy", env={}, onstart=WATCH.replace("DEADLINE", str(int(dead))), target_state="running", cancel_unavail=True)
        if bid: b["price"] = bid
        r = s.api("PUT", f"asks/{o['id']}/", b); n = r.get("new_contract")
        if n: s.api("POST", f"instances/{n}/ssh/", {"ssh_key": open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()})
        if n and not r.get("success"): s.destroy(n); n = None
        return n
    def destroy(s, i):
        try: return s.api("DELETE", f"instances/{i}/", {}).get("success")
        except OSError as e:
            if "no_such_instance" in str(e): return True   # (gone already)
            raise
    def wake(s, i, bid=0): bid and s.api("PUT", f"instances/bid_price/{i}/", dict(client_id="me", price=bid)); s.api("PUT", f"instances/{i}/", dict(state="running"))   # (only a bid can be raised: asked of a fixed contract, vast refuses, and the start after it never came)
    def bill(s, days=3):
        R, tok, t = [], None, int(now())
        while True:
            q = {"select_filters": json.dumps({"day": {"gte": t - days * 86400, "lte": t + 86400}, "type": {"in": ["instance"]}}), "limit": "100", **({"after_token": tok} if tok else {})}; d = s.api("GET", "charges/?" + urllib.parse.urlencode(q)); R += d["results"]; tok = d.get("next_token")
            if not tok: return R
class Ours(OSError): """the store does not answer us: no fault of any machine"""
class Shut(OSError): """the store's list may not be changed just now"""
class Refused(OSError): """a change of the store's list that it does not take: something in it is wrong"""
def running():   # does a coordinator run?
    try: lock().close(); return False
    except SystemExit: return True
def coming():   # what lies in the store whole and has its name still to come: {path: (sha256, size, 0)}. By its hash it can be read already
    out = {}
    for n in os.listdir(D + "/jobs") if os.path.isdir(D + "/jobs") else (): S = read(f"{D}/jobs/{n}/state.json") or {}; out.update({v["path"]: (v["sha"], v["size"], 0) for v in S.get("out", {}).values()}); out.update({f"{n}/{k}": (*v[:2], 0) for k, v in S.get("unnamed", {}).items()})
    for n in os.listdir(D + "/ask") if os.path.isdir(D + "/ask") else (): out.update({x[0]: (x[1], x[2], 0) for x in (read(f"{D}/ask/{n}") or {}).get("F", [])})
    return out
def nameless(): return {f[0] for f in coming().values()}   # nobody may wipe these
class Store:
    """a private repository on Hugging Face: links that open one file for one hour, given out here; the token stays here"""
    repo = os.environ.get("SPOT_REPO") or rentset.C["store"]
    full = property(lambda s: room())
    def call(s, m, u, b=None, h={}):
        k = rentset.key("store_key")
        class No(urllib.request.HTTPRedirectHandler):
            def redirect_request(q, *a): return None
        for i in range(8):   # (a full line at home: the first handshake may time out, or every second connection be reset at once)
          try:
            with urllib.request.build_opener(No).open(urllib.request.Request(u, method=m, data=b, headers={"Authorization": "Bearer " + k, "User-Agent": "python", **({"Accept-Encoding": "gzip"} if "/api/" in u else {}), **h}), timeout=60) as r: through(0, len(b or b"")); return r.status, plain(r), r.headers
          except urllib.error.HTTPError as e: return e.code, plain(e), e.headers
          except (OSError, http.client.HTTPException) as e:
            slow = isinstance(getattr(e, "reason", e), TimeoutError)
            if i == 7 or slow and i >= 2 or m != "GET" and (slow or not isinstance(e, urllib.error.URLError)): raise Ours(f"store: {e}") from None   # (URLError: it broke before the store had the whole question, so it may be asked again; after that only what changes nothing)
            time.sleep(min(.3 * 2 ** i, 5))
    def link(s, path):   # to read
        c, b, h = s.call("GET", f"https://huggingface.co/datasets/{s.repo}/resolve/main/{urllib.parse.quote(path)}")
        if c != 302: raise OSError(f"store: {path}: {c}")
        return h["Location"]
    def links(s, F):   # the same for many at once, F: [(path, sha256, size)]: one question for 200 files (a chain of slabs keeps hundreds, and one by one they cost a new machine minutes)
        out = {}; F = list(F)
        for i in range(0, len(F), 200):
            c, b, _ = s.call("POST", f"https://huggingface.co/datasets/{s.repo}.git/info/lfs/objects/batch", json.dumps(dict(operation="download", transfers=["basic"], objects=[dict(oid=o, size=n) for o, n in dict((x[1], x[2]) for x in F[i:i + 200]).items()], hash_algo="sha256")).encode(), {"Content-Type": "application/vnd.git-lfs+json", "Accept": "application/vnd.git-lfs+json"})
            if c == 200: out.update({o["oid"]: o["actions"]["download"]["href"] for o in json.loads(b)["objects"] if (o.get("actions") or {}).get("download")})
        return [out.get(o) or s.link(p) for p, o, n in F]
    def tree(s, path="", ages=False):   # {path: (sha256, size, age in days)} below path (ages: the list comes in pages of 50 then, not of 1000, and takes minutes; age 0 without)
        out, u = {}, f"https://huggingface.co/api/datasets/{s.repo}/tree/main{urllib.parse.quote('/' + path if path else '')}?recursive=true&expand={str(ages).lower()}"
        while u:
            for i in range(4):   # (a long list; the line may stall)
                try: c, b, h = s.call("GET", u); break
                except OSError:
                    if i == 3: raise
            if c == 404: return out
            if c != 200: raise OSError(f"store: list {path}: {c}")
            age = lambda f: (now() - stamp(f["lastCommit"]["date"])) / 86400 if f.get("lastCommit") else 0
            out.update({f["path"]: (f["lfs"]["oid"], f["size"], age(f)) for f in json.loads(b) if f.get("lfs")}); m = re.search(r'<([^>]+)>; rel="next"', h.get("Link") or ""); u = m and m[1]
        return out
    def lfs(s, F):   # F: [(sha256, size)] to write: {sha256: link, or None if the store has it}
        c, b, _ = s.call("POST", f"https://huggingface.co/datasets/{s.repo}.git/info/lfs/objects/batch", json.dumps(dict(operation="upload", transfers=["basic", "multipart"], objects=[dict(oid=o, size=n) for o, n in F], hash_algo="sha256", ref=dict(name="main"))).encode(), {"Content-Type": "application/vnd.git-lfs+json", "Accept": "application/vnd.git-lfs+json"})
        if c != 200: raise OSError(f"store: links: {c}")
        return {o["oid"]: (o.get("actions") or {}).get("upload") for o in json.loads(b)["objects"] if not o.get("error")}
    def whole(s, oid, size, up, tags):   # is it there, with this size? (parts are joined first; the store counts the hash itself)
        a = s.call("POST", up["href"], json.dumps(dict(oid=oid, parts=tags)).encode(), {"Content-Type": "application/vnd.git-lfs+json"})[:2] if tags and up else ("no link", b"")   # (no link: it was joined already; refused if we joined them before and did not hear the answer: the next lines decide)
        for i in range(4):
            c = s.call("POST", f"https://huggingface.co/datasets/{s.repo}.git/info/lfs/objects/verify", json.dumps(dict(oid=oid, size=size)).encode(), {"Content-Type": "application/vnd.git-lfs+json"})[0]
            if c == 429 or c >= 500: raise Ours(f"store: verify: {c}")   # (it does not say no, it says not now: asked again, and nothing is sent twice)
            if c == 200 or not tags or i == 3: break
            time.sleep(3 + 3 * i)   # (just joined: it may take a moment to see it)
        if c != 200: say("store:", oid[:12], "joined:", a[0], a[1][:120], "there:", c)
        return c == 200
    def used(s): return json.loads(s.call("GET", f"https://huggingface.co/api/datasets/{s.repo}?expand=usedStorage")[1]).get("usedStorage") or 0
    def wipe(s, oids):   # a file taken out of the list still lies there and is paid for, until this (but the same bytes may lie there under another name: those stay)
        K = {f[0] for f in s.tree().values()} | nameless(); oids = [o for o in dict.fromkeys(oids) if o not in K]   # (each once: the store answers 404 to a list with one twice)
        if not oids: return True
        for i in range(5):   # (it answers 500 now and then, and takes the same list a moment later)
            c, b, _ = s.call("POST", f"https://huggingface.co/api/datasets/{s.repo}/lfs-files/batch", json.dumps(dict(deletions=dict(sha=list(oids), rewriteHistory=True))).encode(), {"Content-Type": "application/json"})
            if c < 500 and c not in (404, 409) or i == 4: break
            if c != 404: time.sleep(3 * i + (2 if c != 409 else 15)); continue   # (409: another clean-up is under way)
            h = {o["fileOid"] for o in s.held()}; oids = [o for o in oids if o in h]   # (404: one of them is gone already, and then none of the others was taken)
            if not oids: return True
        if c != 200: raise OSError(f"store: wipe: {c}")
        return True
    def held(s):   # every object that lies there and is paid for, whether a path names it or not
        u = f"https://huggingface.co/api/datasets/{s.repo}/lfs-files"; L = []
        while u:
            c, b, h = s.call("GET", u)
            if c != 200: raise OSError(f"store: held: {c}")
            L += json.loads(b); m = re.search(r'<([^>]+)>; rel="next"', h.get("Link") or ""); u = m and m[1]
        return L
    mine = False   # (true in the coordinator)
    def shut(s, most=150):   # so many seconds the store's list must not be changed: it takes 256 changes an hour and then none; we stay under 150, all programs here together, and a refusal holds as long as it says
        def nums(f):
            try: return [float(x) for x in open(f"{D}/{f}").read().split()]
            except (OSError, ValueError): return []
        t = now(); L = sorted(x for x in nums("commits") if x > t - 3600); return max(0, *(x - t for x in nums("commits.wait")), L[-most] + 3600 - t if len(L) >= most else 0)
    def commit(s, F, gone=()):
        """F: [(path, sha256, size)] get their names in the store, the paths of gone lose theirs: one change of its list, however many they are. While a coordinator runs, all others ask it, and it does that with its own next change"""
        if not s.mine and running(): return s.ask(F, gone)
        told = 0
        while (w := s.shut()) > 0:
            if s.mine: raise Shut(f"store: its list may be changed again in {w:.0f} s")
            told = told or print(f"the store's list may be changed again at {time.strftime('%H:%M', time.gmtime(now() + w))} UTC: waiting (the files lie there, only their names wait)", flush=True) or 1; time.sleep(min(w + 1, 60))
        L = [dict(key="header", value=dict(summary="spot", description=""))] + [dict(key="lfsFile", value=dict(path=p, algo="sha256", oid=o, size=n)) for p, o, n in F] + [dict(key="deletedFile", value=dict(path=p)) for p in gone]
        c, b, h = s.call("POST", f"https://huggingface.co/api/datasets/{s.repo}/commit/main", "\n".join(map(json.dumps, L)).encode(), {"Content-Type": "application/x-ndjson"})
        if c == 429:
            try: w = float(h.get("Retry-After") or 3600)
            except ValueError: w = 3600.
            open(D + "/commits.wait", "w").write(str(now() + w)); say(f"store: too many changes of its list in an hour: none for {w:.0f} s now, as it says")
            if s.mine: raise Shut("store: commit: 429")
            return s.commit(F, gone)
        if c != 200: raise (Refused if c in (400, 404, 422) else OSError)(f"store: commit: {c} {b[:300]!r}")
        try: old = [x for x in open(D + "/commits").read().split() if float(x) > now() - 3600]
        except (OSError, ValueError): old = []
        with open(D + "/commits", "w") as g: g.write("\n".join([*old, f"{now():.0f}"]) + "\n")
    def ask(s, F, gone):
        os.makedirs(D + "/ask", exist_ok=True); f = f"{D}/ask/{now():.3f}-{os.getpid()}-{threading.get_ident()}.json"; write(f, dict(F=[list(x) for x in F], gone=list(gone))); t = now(); told = 0
        while os.path.exists(f):
            time.sleep(1)
            if now() - t > 60 and not told: w = s.shut(); told = 1; print("the names wait for the coordinator's next change of the store's list" + (f", not before {time.strftime('%H:%M', time.gmtime(now() + w))} UTC" if w else "") + "; it makes it also if this program ends", flush=True)
            if (now() - t) % 30 < 1 and not running():   # (it ended: then we do it ourselves)
                try: os.replace(f, f + ".own")
                except OSError: continue
                s.commit(F, gone); os.remove(f + ".own"); return
        b = read(f[:-5] + ".bad")
        if b: os.remove(f[:-5] + ".bad"); raise Refused(b["why"])
class Shell:
    """one ssh call; straight, else through vast's relay"""
    def run(s, m, cmd, data=b"", t=45):
        A = [a for a in (m.get("ssh"), *m.get("ways", [])) if a]; e = "no address yet"
        for a in dict.fromkeys(map(tuple, A)):
            try: r = subprocess.run(["ssh", "-p", str(a[1]), "-i", os.path.expanduser("~/.ssh/id_ed25519"), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={D}/known-{m['id']}", "-o", f"HostKeyAlias={m['id']}", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=12", "-C", "root@" + a[0], cmd], input=data, capture_output=True, timeout=t)
            except subprocess.TimeoutExpired: e = "timeout"; continue
            pk = lambda x: len(zlib.compress(x, 1)) if len(x) < 1 << 20 else len(x)
            through(4400 + pk(r.stdout), 3700 + pk(data))   # (a call by itself, measured: 3.7 KB out, 4.4 KB in)
            if r.returncode != 255: m["ssh"] = list(a); return r.returncode, r.stdout
            e = r.stderr.decode(errors="replace").strip()[-120:]
        raise OSError("ssh: " + e)
    def kit(s, m, J):
        b = io.BytesIO()
        with tarfile.open(fileobj=b, mode="w") as t:
            for n, d in (("spotw.py", open(H + "/spotw.py", "rb").read()), ("job.json", json.dumps(J).encode())): i = tarfile.TarInfo(n); i.size = len(d); t.addfile(i, io.BytesIO(d))
        c, o = s.run(m, "mkdir -p /root/spot && cd /root/spot && tar xof - && command -v zstd > /dev/null && python3 spotw.py stop && python3 spotw.py start && echo STARTED", b.getvalue()); return b"STARTED" in o
    def talk(s, m, d):
        c, o = s.run(m, "python3 /root/spot/spotw.py talk", json.dumps(d).encode())
        try: return json.loads(o)
        except ValueError: raise OSError(f"talk: code {c}") from None
V, ST, SH = Vast(), Store(), Shell()

# -- nothing of ours goes to a stranger's machine unseen
def verdict(b):
    R = {}
    for k, n, *w in (l.split("\t") for l in b.decode(errors="replace").splitlines() if re.match("CLEAN\t|REFUSED\t", l)): R[n] = "CLEAN" if k == "CLEAN" else (R.get(n, "") + "; " + " ".join(w)).strip("; ")
    return R
def names(F, *a):   # F: [(name, link or file)]: {name: "CLEAN" or what is wrong}; the words that it looks for lie in $SPOT/words.tsv
    v = next((p for p in (D + "/venv/Scripts/python.exe", D + "/venv/bin/python") if os.path.exists(p)), sys.executable)
    r = subprocess.run([v, "-I", H + "/names.py", D + "/words.tsv", *(a or ["-"])], input="".join(f"{n}\t{u}\n" for n, u in F).encode(), capture_output=True)
    R = verdict(r.stdout)
    if r.returncode not in (0, 1) or b"Traceback" in r.stderr or len(R) < len(F): raise OSError("names.py: " + re.sub(r"https?://\S+", "LINK", r.stderr.decode(errors="replace"))[-200:])
    return R
def looked(): return {l[1]: l[2] for l in table("looked.tsv")}   # {sha256: "CLEAN" or what is wrong}; the last counts
def own(j):   # what a machine of this job gets from us: packages of the store, and the job's words
    d = f"{D}/jobs/{j.n}/"; return [(f["store"], f["sha256"], None) for f in j.J["files"] if f.get("store")] + [(f"jobs/{j.n}/{x}", spotw.sha(d + x), d + x) for x in ("job.json", "pieces.txt")]
def home(p, o, n, k=6, part=1 << 22, old=2700, late=30, slow=2e4):   # a big file of the store, here: in parts over a few connections, never faster than wire.py lets all programs here together, and with a new link before the old one is spent (it lives an hour); deleted by who asked
    f = f"{D}/look-{o[:16]}"; L = ["", 0]; mu = threading.Lock(); assert shutil.disk_usage(D).free > n + 5e9 * (n > 1e9), f"no room here to look at {p}"
    def link(bad=None):
        with mu:
            if L[0] in ("", bad) or now() - L[1] > old: L[:] = [ST.link(p), now()]
            return L[0]
    def get(a):
        e = min(n, a + part); bad = None
        for i in range(60):
            try:
                u = link(bad); bad = None
                t = now(); m = a
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python", "Range": f"bytes={a}-{e - 1}"}), timeout=60) as r:
                    while a < e and (b := r.read1(1 << 18)):
                        with mu: g.seek(a); g.write(b)
                        a += len(b); wire.take(len(b))
                        if now() - t > late and a - m < slow * (now() - t): break   # (one slow connection held a whole file up for five minutes: the rest of its part comes over a new one)
                if a >= e: return
            except (OSError, http.client.HTTPException) as x: bad = u if getattr(x, "code", 0) in (401, 403, 404) else None; time.sleep(min(20, i))
        raise OSError(f"store: {p} does not come, at {a}")
    try:
        with open(f, "wb") as g, cf.ThreadPoolExecutor(k) as ex: list(ex.map(get, range(0, n, part)))
        assert spotw.sha(f) == o, f"{p} came with other bytes"; return f
    except BaseException: os.path.exists(f) and os.remove(f); raise
BIG = 3e8
def look(F, on=None):
    if on: return {q[0]: afar(q, on) for q in F}
    N = {}; [N.update(ST.tree(d)) for d in {n.rpartition("/")[0] for n, o, f in F if not f}]; R = {}; big = lambda q: N.get(q[0], (0, 0))[1] * (not q[2]) > BIG
    for G in [[q for q in F if not big(q)]] + [[q] for q in F if big(q)]:
        h = home(*G[0][:2], N[G[0][0]][1]) if G and big(G[0]) else None
        try: r = names([(n, h or f or ST.link(n)) for n, o, f in G]) if G else {}
        finally: h and os.remove(h)
        [line("looked.tsv", time.strftime("%dT%H:%M", time.gmtime()), o, r[n], n) for n, o, f in G]; R.update(r)
    return R
def afar(q, on):   # a big one, read on a machine that has it or may have it: our own words stay here, so its names and its texts come home (of those over 1 MB the different words) and are looked at with them; before that it counts as not looked at
    n, o, _ = q; t = D + "/texts-" + o[:12] + ".tgz"
    with open(H + "/names.py", encoding="utf8") as g: c, b = SH.run(on, "nice -n 19 python3 -c 'import sys,json,types,io,tempfile,base64; d=json.load(sys.stdin); w=types.ModuleType(\"names\"); exec(d[\"src\"],w.__dict__); sys.stdin=io.StringIO(d[\"F\"]); t=tempfile.mktemp(); w.main([\"/dev/null\",\"--texts\",t,\"-\"]); b=open(t,\"rb\").read(); w.os.remove(t); assert len(b)<1<<26,len(b); print(\"TEXTS\\t\"+base64.b64encode(b).decode())'", json.dumps(dict(src=g.read(), F=f"{n}\t{ST.link(n)}\n")).encode(), 3600)
    R = verdict(b); assert not c and list(R) == [n] and b"\nTEXTS\t" in b, f"{on['label']}: code {c}"
    with open(t, "wb") as g: g.write(base64.b64decode(b.rpartition(b"\nTEXTS\t")[2]))
    w = names([(t, t)])[t]; os.remove(t); big = b.count(b"\nBIG\t") + b.startswith(b"BIG\t")
    r = "CLEAN" if R[n] == w == "CLEAN" else "; ".join(x for x in (R[n], w) if x != "CLEAN"); line("looked.tsv", time.strftime("%dT%H:%M", time.gmtime()), o, r, f"{n} (its bytes on {on['label']}, its names and texts here{f'; {big} texts over 1 MB by their different words' if big else ''})"); return r

# papyri of which nothing may lie on a machine that vast does not call verified (a pattern, "closed" in settings.json; none if it is not there). A job is of them if its name, its words, its packages' names or its pieces say so, or by "closed": true; what it says of "verified" itself then does not count
CLOSED = re.compile(rentset.C["closed"] or r"(?!)")
def closed(*x): return any(CLOSED.search(str(q)) for q in x)
def sure(m, what):   # before something goes to a machine by hand
    h = m["label"].split(":")[0]; w = [i.get("verification") for i in V.list() if h in (i.get("label"), i.get("public_ipaddr"), i.get("ssh_host"))]
    assert w and set(w) == {"verified"}, f"{what} is of a papyrus that only goes to verified machines; {m['label']} is {w or 'not one of ours'}"
class Job:
    def __init__(s, n):
        s.n, s.d = n, os.path.join(D, "jobs", n); s.k = s.stamps(); s.load(); s.S = read(s.d + "/state.json") or dict(seq=0, m={}, lease={}, bad={}, tries={}, spent=0., paused="", kept={}, wait=0, fails=0); [s.S.setdefault(k, {}) for k in ("out", "unnamed", "ungone")]; s.P = {}   # (out: pieces that lie in the store whole, unnamed: the same of keep/, both without a name there yet; ungone: names to be taken out)
        for l in open(s.d + "/pieces.txt", encoding="utf8"):
            q = l.rstrip("\n").split("\t"); q[0] and s.P.setdefault(q[0], dict(name=q[0], arg=json.loads(q[1]) if len(q) > 1 and q[1] else None, w=float(q[2]) if len(q) > 2 else 1.))
        s.done = {}   # name: line; the first counts
        for l in table(f"jobs/{n}/done.tsv"): s.done.setdefault(l[1], l)
        for m in s.S["m"].values():   # links that have done their work
            K = m.get("links") or {}; [K.pop(k) for k in list(K) if k in s.done or k in s.S["kept"] or m.get("gone") and now() - m.get("end", 0) > 7200]
    def stamps(s): return tuple(os.path.getmtime(s.d + "/" + f) for f in ("job.json", "pieces.txt"))
    def load(s): s.J = {**DEF, **read(s.d + "/job.json", {})}; s.cmd = hashlib.sha256(json.dumps([s.J.get(x) for x in ("files", "setup", "each", "prep", "serve", "env")]).encode()).hexdigest()[:12]; s.J["closed"] = bool(s.J.get("closed")) or closed(s.n, *(s.J.get(x) for x in ("setup", "each", "prep", "serve", "env")), *(f.get(x) for f in s.J.get("files", []) for x in ("store", "to", "unpack")), open(s.d + "/pieces.txt", encoding="utf8").read()); s.J["verified"] = s.J["verified"] or s.J["closed"]; e = s.J.get("end"); s.end = datetime.datetime.fromisoformat(e.replace("Z", "+00:00")).timestamp() if e else 0
    def save(s):
        for i in range(20):
            try:
                with MU: return write(s.d + "/state.json", s.S)
            except RuntimeError: time.sleep(.01)   # (a machine's thread wrote into it just then)
    def secs(s, gpu=None):   # what a piece of weight 1 takes, by the last thirty
        L = [float(l[3]) / s.P[l[1]]["w"] for l in list(s.done.values())[-90:] if l[1] in s.P and (gpu is None or l[6] == gpu)][-30:]; return statistics.median(L) if L else s.J["piece_min"] * 60 if gpu is None else s.secs()
    def todo(s): return [n for n in s.P if n not in s.done and n not in s.S["out"] and n not in s.S["lease"] and n not in s.S["bad"]]
    def left(s): return sum(s.P[n]["w"] for n in s.P if n not in s.done and n not in s.S["out"] and n not in s.S["bad"]) * s.secs()
    def live(s): return [m for m in s.S["m"].values() if not m.get("gone")]
    def cost(s, m): h = max(0, (m.get("end") or now()) - m["up"]) / 3600 if m.get("up") else 0; return h * m["dph"] + ((m.get("rx") or 0) * m.get("dn", 0) + (m.get("tx") or 0) * m.get("upc", 0)) / 1e9
    def spent(s): return s.S["spent"] + sum(s.cost(m) for m in s.live() if not m.get("guest"))
    def wait(s): return s.S["paused"] or (s.end and now() > s.end and "past its end time") or ""
def jobs(): os.makedirs(D + "/jobs", exist_ok=True); return [Job(n) for n in sorted(os.listdir(D + "/jobs")) if os.path.exists(f"{D}/jobs/{n}/pieces.txt")]

class Run:
    gap = 60   # seconds between two clean-ups of the store
    def __init__(s): s.A = {j.n: j for j in jobs()}; s.t = {}; s.pool = cf.ThreadPoolExecutor(24); s.stop = False; s.C = []; s.old = []; s.nope = {}; s.fly = {}; s.last = now()
    # -- a machine's end: its pieces go back to the list, what it did is written down
    def end(s, j, m, why, hours=0):
        with MU:
            if m.get("gone") or m.get("ending"): return
            m["ending"] = 1
        if not m.get("guest"):
            try: V.destroy(m["id"])
            except OSError as e:
                if " 404 " not in str(e): say(j.n, m["label"], "cannot destroy yet:", e); m["dying"] = why; m["ending"] = 0; return
        with MU:
            m["gone"] = why; m["end"] = now(); n = [p for p, l in j.S["lease"].items() if l["m"] == m["label"]]
            for p in n:
                del j.S["lease"][p]; b = ((m.get("q") or {}).get("begun") or {}).get(p)
                if b is None: continue
                b = m.get("heard", now()) - b - 5; F = {k for k, (l, t) in j.S.get("from", {}).items() if l == m["label"] and t >= b and k in j.S["kept"] and not k.startswith("keep/failed/")}
                if F: j.S.setdefault("left", {})[p] = sorted(F | set(j.S.get("left", {}).get(p, [])))
            c = j.cost(m); j.S["spent"] += 0 if m.get("guest") else c
            up = (m["end"] - m["up"]) if m.get("up") else 0; j.S["fails"] = 0 if m.get("n") or why == "done" else j.S["fails"] + (why.split(":")[0] in ("setup", "job"))
            if why.startswith("outbid") and up < 3600: j.S["lost"] = j.S.get("lost", 0) + 1; j.S["lost"] == j.J["bid_lost"] and say(j.n, "bids no longer: so many machines were taken within an hour:", j.S["lost"])
            say(j.n, m["label"], "ENDS:", why, f"| up {up / 60:.0f} min, {m.get('n', 0)} pieces, {len(n)} back to the list, ${c:.2f}")
            if why.startswith("job: the job ends again"):   # one of its pieces may be what ends the program: they come last from now on, and alone; one that does it alone, on a second machine, is left out
                C = j.S.setdefault("crash", {}); C.update({p: C.get(p, 0) + 1 for p in n})
                if len(n) == 1 and C[n[0]] > 1: j.S["bad"][n[0]] = why[:300]; j.S["fails"] = 0; say(j.n, n[0], "is left out: the job's program ends on it")
            line("lives.tsv", int(m["rent"]), j.n, m["label"], m["id"], m["gpu"], m["machine"], m.get("bid"), round(m["dph"], 4), round(up), round(m.get("work", 0)), m.get("n", 0), round(c, 3), why, *(m.get("stood") or [0, 0]), *([0, 0] if m.get("guest") else s.safe(V.stands, m["machine"]) or [0, 0]))   # (lowest bid and on demand, at the start and at the end)
            if hours: line("hosts.tsv", int(now()), m["machine"], hours if j.done or not why.startswith("job") else 1, why)   # (a job that never yet made a piece anywhere may be the one at fault: then for an hour only, or the same host is the cheapest again a minute later)
            if j.S["fails"] >= 3: j.S["paused"] = f"three machines in a row failed at the start, last: {why}"[:300]; say(j.n, "PAUSED:", j.S["paused"])
            j.save()
    # -- one look at a machine
    def look(s, j, m, i):
        t = now(); a = (i or {}).get("actual_status"); J = j.J
        if m.get("dying"): return s.end(j, m, m["dying"])
        if not m.get("guest"):
            m["missing"] = m.get("missing", 0) + 1 if i is None else 0
            if i is None: return s.end(j, m, "vanished", 0 if m.get("up") else 6) if m["missing"] > (2 if m.get("up") else 6) else None
            m.update(ways=[w for w in ([(i.get("public_ipaddr") or "").strip(), (i.get("ports") or {}).get("22/tcp", [{}])[0].get("HostPort")], [i.get("ssh_host"), i.get("ssh_port")]) if w[0] and w[1]], dph=i.get("dph_total") or m["dph"], dn=i.get("inet_down_cost") or 0, upc=i.get("inet_up_cost") or 0)
            out = a in ("exited", "stopped") or (i.get("intended_status") == "stopped" and a != "running")
            if out and m.get("kit") and t - m.get("heard", t) > 900 and not m.get("woken"): m["woken"] = t; say(j.n, m["label"], "stopped while we were away, with results perhaps: woken"); return V.wake(m["id"], J["max_bid"] if i.get("is_bid") else 0)
            if out and (t - m.get("woken", 0) < 360 or not m.get("up") and t - m["rent"] < 60): return   # (a new one may be called stopped for its first seconds)
            if out: return s.end(j, m, "outbid") if m.get("up") else s.end(j, m, "outbid before it was up", 2)   # (its disk costs on, and it may wait for ever: away with it)
            if a == "running" and not m.get("up"): m["up"] = t
            if not m.get("up"): return s.end(j, m, f"slow start: {(i.get('status_msg') or a or '?')[:60]}", 48) if t - m["rent"] > J["boot_max"] * 60 else None
            if "error" in (i.get("status_msg") or "").lower() and not m.get("kit"): return s.end(j, m, "slow start: " + i["status_msg"][:80], 48)
        if m.get("ready") and not m.get("quiet") and t - m.get("heard", 0) < s.beat * (1 if now() - m.get("hot", 0) > 90 else .4): return   # (one that only works need not be asked in every round: thirty of them were 100 MB an hour through the line at home)
        if m.get("kit") and m.get("cmd") != j.cmd and not m.get("guest") and not J["later"] and not s.unseen(j): m.update(kit=0, ready=0, read=0, anew=0); say(j.n, m["label"], "gets the job's new commands and files; its piece in hand begins anew")
        try:
            if not m.get("kit"):
                if not SH.kit(m, s.desc(j, m)): raise OSError("not ready")
                m["kit"] = t; m["cmd"] = j.cmd; m["quiet"] = 0; say(j.n, m["label"], f"answers, {t - m['rent']:.0f} s after renting")
                with MU: s.deal(j)   # (its first pieces go along at once: it begins them when its files are there, whether we can be heard then or not)
            s.hear(j, m, SH.talk(m, s.word(j, m)))
            m["quiet"] = 0; m["heard"] = t
            if J["read"] and not m.get("guest") and t - m.get("read", 0) > 1500: SH.talk(m, s.word(j, m, read={p: ST.link(p) for q in J["read"] for p in ST.tree(q.rpartition("/")[0]) if p.startswith(q)})); m["read"] = t   # (links to files of the store that the job reads in parts, tools/rent/tars.py: they live an hour)
        except Ours as e: m["quiet"] = 0; m["why"] = str(e)[:100]; m["miss"] = now()   # (nobody asked the machine: it is not silent)
        except OSError as e:
            if f"store: {j.n}/keep/" in str(e) and s.safe(s.resync, j): m["quiet"] = 0; return   # (404: a file of keep/ that is no longer there)
            m["quiet"] = m.get("quiet") or t; m["why"] = str(e)[:100]; m["miss"] = now()
            lim = s.patience(j, m)
            if now() - m["quiet"] > lim and not m.get("guest"): s.end(j, m, f"silent: {m['why']}", 24 if not m.get("n") else 6)
    def patience(s, j, m):   # how long a machine may be silent: the longer, the more would be lost with it; and longer if others are not heard either (then it is our own line)
        lim = j.J["silent_max"] * 60; B = (m.get("q") or {}).get("begun") or {}; lim = max(lim, min(900, .25 * max([b for p, b in B.items() if p in j.P] or [0])))
        O = [x for a in list(s.A.values()) for x in a.live() if x is not m and x.get("ready")]
        return max(lim, 900) if O and sum(now() - x.get("miss", 0) < 300 for x in O) * 3 >= len(O) else lim
    def unseen(s, j):   # its packages that have not passed; the look goes on beside the round
        if j.k != j.stamps(): return "job.json, just changed"
        C = looked(); U = [f for f in own(j) if C.get(f[1]) != "CLEAN"]; new = [f for f in U if f[1] not in C]
        big = {f["store"] for f in j.J["files"] if f.get("store") and f.get("size", 0) > 3e8}   # (big ones each by itself: a link lives an hour, and what has passed stays passed. All are read here, big ones too: what nobody has read goes to no rented machine, not even to be read there)
        if new: s.once(f"look {j.n}", lambda: [say(j.n, "NOT SENT:", n, w[:300]) for G in ([[f for f in new if f[0] not in big]] + [[f] for f in new if f[0] in big]) if G for n, w in look(G).items() if w != "CLEAN"], 0)
        return " ".join(f[0] for f in U)
    def resync(s, j):   # keep/ of a job as it lies in the store now: its owner may have taken files out by hand, or put some there
        T = {p[len(j.n) + 1:]: [f[0], f[1]] for p, f in ST.tree(f"{j.n}/keep").items()}
        with MU:
            K = j.S["kept"]; new = lambda k: k in j.S["unnamed"] or k in j.S["ungone"] or now() - (j.S.get("from", {}).get(k) or [0, 0])[1] < 900   # (what came just now may not be in the list yet)
            gone = [k for k in K if T and k not in T and not new(k)]; come = {k: v for k, v in T.items() if K.get(k) != v and not new(k)}; [K.pop(k) for k in gone]; K.update(come)
        if gone or come: say(j.n, "keep/ is not as it was in the store:", len(gone), "gone,", len(come), "new:", " ".join([*gone, *come])[:200])
        return len(gone) + len(come)
    def desc(s, j, m):   # job.json for a machine: files with fresh links
        J = j.J; F = []
        if m.get("guest"): return dict(guest=True, files=[], rate=J.get("guest_rate", 30))   # (beside another's work, on a machine that is not ours: it only sends what lies in keep/)
        for f in J["files"]: F.append({**{k: v for k, v in f.items() if k != "store"}, **({"url": ST.link(f["store"])} if f.get("store") else {})})
        T = [f.get("to") or "" for f in F]   # (a file that the job itself puts into keep/ is not brought a second time, into the same place at the same moment)
        K = [(k, o, n) for k, (o, n) in sorted(j.S["kept"].items(), key=lambda x: x[1][1]) if not k.startswith("keep/failed/") and not any(("/" + q).endswith("/" + k) for q in T)]
        for (k, o, n), u in zip(K, ST.links([(f"{j.n}/{k}", o, n) for k, o, n in K])): F.append(dict(url=u, sha256=o, size=n, to=k, late=not any(re.match(r, k[5:]) for r in J["keep_first"])))
        return {**{k: J[k] for k in ("each", "prep", "serve", "setup", "env", "ahead", "idle", "ram", "min_cpu") if k in J}, "min_net": pace_net(J, m["gpu"]), "gpu": bool(J["gpu"]), "probe": PROBE, "files": F}
    def left(s, j, m):   # what other machines had kept of the pieces that this one has now: links to it, good for an hour
        with MU: L = {p: [(k, *j.S["kept"][k]) for k in K if k in j.S["kept"]] for p, K in j.S.get("left", {}).items() if j.S["lease"].get(p, {}).get("m") == m["label"] and p not in ((m.get("q") or {}).get("begun") or {})}
        C = m.setdefault("left", {}); [C.pop(p) for p in list(C) if p not in L]
        for p, F in L.items():
            if now() - C.get(p, [0])[0] > 2400: C[p] = [now(), [dict(url=u, sha256=o, size=n, to=k) for (k, o, n), u in zip(F, ST.links([(f"{j.n}/{k}", o, n) for k, o, n in F]))]]
        return {p: c[1] for p, c in C.items()}
    def word(s, j, m, **k):   # what the machine is told
        L = {} if m.get("guest") else s.left(j, m)
        with MU: return dict(lease=[{**j.P[p], **({"left": L[p]} if p in L else {})} for p, l in j.S["lease"].items() if l["m"] == m["label"] and p in j.P], drop=m.get("drop", []), ack=m.get("ack", []), ackof={k: j.S["kept"][k][0] for k in m.get("ack", []) if k in j.S["kept"]}, badack=m.get("badack", []), dropack=m.get("dropack", []), deadline=0 if m.get("guest") else m["dead"], **k)
    def hear(s, j, m, q):   # what it says
        if not q.get("t"): raise OSError("no status yet")
        J, S, L = j.J, j.S, m["label"]; t = now(); links = {}; g = q.get("gpu")
        if q.get("up", 0) < (m.get("q") or {}).get("up", 0): m["asked"] = {}   # (its daemon began anew: the links it had are lost)
        for k in ("rx", "tx"):   # (the kernel counts from its start: a host that starts a machine anew must not make its traffic forgotten. It did once)
            if q.get(k) is None: continue
            n, o = q[k], m.get("raw_" + k, m.get(k) or 0); m["raw_" + k] = n; m[k] = (m.get(k) or 0) + (n - o if n >= o else n)
        m.update(q={k: q.get(k) for k in ("stage", "gpu", "cpu", "begun", "net", "card", "disk", "said", "up")}, waits=len(q["ship"]), ack=[], badack=list(q.get("bad", {})), dropack=q.get("dropped", []))
        if q.get("err"): why = q["err"]; return s.end(j, m, why if re.match("net|card|memory|cpu", why) else ("job: " if q["stage"] == "work" else "setup: ") + why, 72 if re.match("net|card|memory|cpu", why) else 6)
        if q["stage"] != "work":   # (a worker that began anew, after hours perhaps, looks through its files again: its set-up counts from then)
            if m.get("ready") and not m.get("anew"): m["anew"] = t; say(j.n, L, "its worker began anew")
            return s.end(j, m, "setup: too slow", 24) if t - (m.get("anew") or m["kit"]) > J["setup_max"] * 60 and not m.get("guest") else None
        m.pop("anew", None)
        if not m.get("ready"): m["ready"] = t; say(j.n, L, f"ready {t - m['rent']:.0f} s after renting; {q['card']}")
        with MU:
            for p in q.get("dropped", []): S["lease"].pop(p, None) if S["lease"].get(p, {}).get("m") == L else None
            m["drop"] = [p for p in m.get("drop", []) if p not in q.get("dropped", []) and p in q["lease"] and p not in q["begun"]] + [p for p in q["lease"] if p not in j.P and p not in q["begun"]]   # (and what is no longer in the list)
            for p, why in q.get("bad", {}).items():
                if S["lease"].get(p, {}).get("m") != L: continue
                del S["lease"][p]; T = S["tries"].setdefault(p, []); T.append(m["machine"]); m["bad"] = m.get("bad", 0) + 1; say(j.n, L, p, "failed:", why[:200])
                if len(T) >= 3 or len(set(T)) >= 2: S["bad"][p] = why[:300]; say(j.n, p, "is left out: it failed on", len(T), "tries")
            room = 8e9   # (what can be sent within the hour that a link lives: the small ones first)
            for k, f in sorted(q["ship"].items(), key=lambda x: (x[1]["kind"] != "piece", x[1]["size"])):
                if f["kind"] == "piece" and (k in j.done or k in S["out"]): m["ack"].append(k)   # (counted already: the first copy counts)
                elif f["kind"] == "keep" and tuple(S["kept"].get(k, ())) == (f["sha256"], f["size"]): m["ack"].append(k); m.get("asked", {}).pop(k, None)
                elif f.get("put") == 1: s.C.append((j, m, k, f))
                elif "put" not in f and room > 0 and t - m.setdefault("asked", {}).get(k, 0) > 600 and len(links) < 50: links[k] = f; room -= f["size"]
        if links and s.t.get("full"): links = {}   # (the store is full: results wait on the machines)
        if links:
            with s.t.setdefault("lk", threading.Lock()): U = ST.lfs([(f["sha256"], f["size"]) for f in links.values()])
            W = {}
            for k, f in links.items():
                if f["sha256"] not in U: continue
                u = U[f["sha256"]]; m["asked"][k] = t
                if u is None: s.C.append((j, m, k, f))   # (the store has it)
                else: W[k] = {**u, "oid": f["sha256"]}; m.setdefault("links", {})[k] = u
            j.save()   # (a link that only we had and lost with our end cannot be closed any more: the file would have to be sent again)
            try: W and SH.talk(m, s.word(j, m, links=W)); m["hot"] = t
            except OSError: [m["asked"].pop(k, None) for k in W]; raise
        if m.get("bad", 0) >= 3 and not m.get("n"): return s.end(j, m, "job: three pieces failed here and none came out", 24)
        w = q.get("mute", 0) / 60
        if not m.get("guest") and q["ship"] and w > J["mute_max"] * (1 if (g is None or g < 5) and (q.get("cpu") or 0) < 1 else 3): return s.end(j, m, f"net: it cannot send its results, for {w:.0f} min", 24)   # (its card idles; one that still works has three times as long. A host that lost its name lookup stood for 20 minutes)
        # hanging: pieces in hand, the card cold, the processors idle and not a line written, and still so after a sixth of hang_max (a job may write its lines elsewhere, and wait a moment for disk or line)
        cold = q["lease"] and not m.get("guest") and (g is None or g < 5) and (q.get("cpu") or 0) < .5 and not q["ship"]
        # .. or it goes on writing lines, but for three times hang_max nothing works and nothing comes in (once a program had passed a piece over and said every minute that it waits, for 95 minutes)
        if not cold: m.pop("low", None)
        elif "low" not in m or q["rx"] - m["low"][1] > 5e7: m["low"] = [t, q["rx"]]
        cold = cold and ((q.get("said") or 0) > J["hang_max"] * 60 or t - m["low"][0] > J["hang_max"] * 180)
        if not cold: m.pop("cold", None)
        cold = cold and t - m.setdefault("cold", t) > J["hang_max"] * 10
        if cold and not m.get("again"): m.pop("cold"); m.pop("low"); m["again"] = t; say(j.n, L, "hangs: the job is begun again"); SH.talk(m, s.word(j, m, restart=1))
        elif cold and t - m["again"] > J["hang_max"] * 60: return s.end(j, m, "hang", 24)
        # .. or a processor is busy without end: the card is cold, and a piece has taken eight times as long as its like (a fit that never ended kept a card for 76 minutes). The machine goes, and the piece counts as tried there
        far = [p for p, v in (q.get("begun") or {}).items() if p in j.P and v > max(8 * j.secs(m["gpu"]) * j.P[p]["w"], J["hang_max"] * 180)] if len(j.done) >= 8 and not m.get("guest") and (g is None or g < 5) and not q["ship"] else []
        if not far: m.pop("far", None)
        elif t - m.setdefault("far", t) > J["hang_max"] * 10:
            for p in far:
                T = S["tries"].setdefault(p, []); T.append(m["machine"])
                if len(set(T)) >= 2: S["lease"].pop(p, None); S["bad"][p] = "it never ends"; say(j.n, p, "is left out: it never ended on", len(T), "machines")
            return s.end(j, m, f"hang: {far[0]} takes more than eight times as long as others", 24)
    # -- what was sent is looked at, and if it lies in the store whole, it is out: the machine need not keep it, and has a free hand. Its name there comes a little later, for all machines together, and then it counts
    def count(s):
        with MU: C, s.C = s.C, []
        mark = lambda f: [f.get("tags"), f.get("at")]
        def stale(m, k, f): q = m.get("stale", {}).get(k); return q and q[0] == mark(f) and (f.get("at") or now() - q[1] < (300 if f.get("tags") else 20))   # (told of before it knew that this did not arrive: closed with the new link, the old parts would spoil the sending that is under way. The same bytes sent anew have the same tags, and another time)
        C = [c for c in {(c[1]["label"], c[2], c[3]["sha256"]): c for c in C}.values() if c[2] not in c[0].done and c[2] not in c[0].S["out"] and c[0].S["kept"].get(c[2]) != [c[3]["sha256"], c[3]["size"]] and not stale(*c[1:])][:100]; ok = []   # (each once, and none that counts since; the others are told of again)
        def there(c):
            j, m, k, f = c
            try: r = ST.whole(f["sha256"], f["size"], m.get("links", {}).get(k), f.get("tags"))
            except OSError: r = None
            if r is False: m.get("asked", {}).pop(k, None); m.setdefault("stale", {})[k] = [mark(f), now()]; say(j.n, m["label"], k, "did not arrive whole: once more"); return SH.talk(m, s.word(j, m, again=[k]))
            return r
        for c, r in zip(C, s.pool.map(lambda c: s.safe(there, c), C)): r is True and ok.append(c)
        if not ok: return
        with MU:
            for j, m, k, f in ok:
                S = j.S; v = [f["sha256"], f["size"]]
                if f["kind"] == "keep":
                    u = S["unnamed"].get(k); had = u[2] if u else k in S["kept"] or k in S["ungone"]; S["ungone"].pop(k, None)   # (had: an older one stands in the list under this name)
                    if u and u[0] != v[0]: s.old.append(u[0])   # (written anew before it had its name)
                    S["unnamed"][k] = [*v, had]; S["kept"][k] = v; S.setdefault("from", {})[k] = [m["label"], int(now())]; continue
                if k in j.done or k in S["out"]: continue
                S["out"][k] = dict(sha=v[0], size=v[1], path=f"{j.n}/out/{k}{f['ext']}", line=[k, m["label"], f["secs"], v[1], v[0], m["gpu"], m["machine"]]); S["lease"].pop(k, None); S.get("left", {}).pop(k, None); m["n"] = m.get("n", 0) + 1; m["work"] = m.get("work", 0) + f["secs"]
            for j in {id(c[0]): c[0] for c in ok}.values():
                for k in s.rotate(j, [c[2] for c in ok if c[0] is j]):
                    v = j.S["kept"].pop(k); u = j.S["unnamed"].pop(k, None); u and s.old.append(v[0])
                    if not u or u[2]: j.S["ungone"][k] = v[0]
        for j in {id(c[0]): c[0] for c in ok}.values(): j.save()
        with MU:   # (only now is the machine told that it may let go)
            for j, m, k, f in ok: m.setdefault("ack", []).append(k); m["hot"] = now(); m.get("links", {}).pop(k, None); m.get("asked", {}).pop(k, None); m.get("stale", {}).pop(k, None)
    beat = float(os.environ.get("SPOT_BEAT", 30))   # seconds between two questions to a machine that works; .4 of it while it sends
    every = float(os.environ.get("SPOT_EVERY", 180))   # seconds between two changes of the store's list (with one a round, and a hundred and forty by hand beside them, the store took none for an hour)
    def name(s):
        """all that lies in the store without a name gets it, in one change of its list, and what other programs here ask for with it"""
        with MU: O = [(j, k, dict(v)) for j in s.A.values() for k, v in j.S["out"].items()]; K = [(j, k, list(v)) for j in s.A.values() for k, v in j.S["unnamed"].items()]; X = [(j, k, o) for j in s.A.values() for k, o in j.S["ungone"].items()]
        d = D + "/ask"; Q = {f"{d}/{n}": q for n in sorted(os.listdir(d)) if n.endswith(".json") for q in [read(f"{d}/{n}")] if q} if os.path.isdir(d) else {}
        if not (O or K or X or Q) or now() - s.t.get("named", 0) < s.every / (3 if Q else 1) or ST.shut() > 0: return
        s.t["named"] = now(); F = {v["path"]: (v["sha"], v["size"]) for j, k, v in O}; F.update({f"{j.n}/{k}": tuple(v[:2]) for j, k, v in K}); G = {f"{j.n}/{k}" for j, k, o in X} - {*F}
        def do(F, G, Q): ST.commit([(p, *v) for p, v in {**F, **{x[0]: (x[1], x[2]) for q in Q.values() for x in q["F"]}}.items()], sorted({*G, *(p for q in Q.values() for p in q["gone"])} - {*F})); return [os.remove(f) for f in Q]
        def own():
            with MU:
                for j, k, v in O:
                    if k in j.S["out"] and k not in j.done: l = [int(now()), *v["line"]]; line(f"jobs/{j.n}/done.tsv", *l); j.done[k] = list(map(str, l))
                    j.S["out"].pop(k, None)
                for j, k, v in K: j.S["unnamed"].get(k) == v and j.S["unnamed"].pop(k)
                for j, k, o in X: j.S["ungone"].get(k) == o and (j.S["ungone"].pop(k), s.old.append(o))
            for j in {id(x[0]): x[0] for x in [*O, *K, *X]}.values(): j.save()
        try: do(F, G, Q); return own()
        except Shut: return
        except Refused as e: say(e); say("the store does not take that change: ours and the others' by themselves now")
        except OSError as e: return say(e)
        try:   # something in it is wrong; whose it is shows when each goes alone
            for f, q in Q.items():
                try: do({}, (), {f: q})
                except Refused as e: write(f[:-5] + ".bad", dict(why=str(e))); os.remove(f)
            if F or G: do(F, G, {}); own()
        except Shut: return
        except Refused as e:   # ours: a name that somebody took out already, or a file that is not there after all
            T = {j.n: ST.tree(j.n) for j in {id(x[0]): x[0] for x in X}.values()}; no = [(j, k, v) for j, k, v in [*O, *K] if ST.whole(*((v["sha"], v["size"]) if isinstance(v, dict) else v[:2]), None, None) is False]
            with MU:
                for j, k, o in X: f"{j.n}/{k}" not in T[j.n] and j.S["ungone"].pop(k, None)
                for j, k, v in no: j.S["out"].pop(k, None) if isinstance(v, dict) else (j.S["unnamed"].pop(k, None), j.S["kept"].pop(k, None)); say(j.n, k, "is not in the store after all")
            say("store: ours is not taken:", e)
        except OSError as e: say(e)
    def once(s, n, f, t):   # beside the round, one at a time; waited for at most t seconds
        if not s.fly.get(n) or s.fly[n].done(): s.fly[n] = s.pool.submit(s.safe, f)
        t and cf.wait([s.fly[n]], timeout=t)
    def wash(s): o = list(s.old); s.t["washed"] = now(); s.safe(ST.wipe, o) and s.old.__delitem__(slice(len(o)))   # (what was taken out of the list is paid for until this)
    def rotate(s, j, new):   # of saves only the last few stay
        out = []
        for pre, n in j.J["keep_last"].items():
            K = {k: k.rpartition("/")[2].partition(".")[0] for k in {*j.S["kept"], *new} if k.startswith("keep/" + pre)}; last = sorted({*K.values()})[-n:]; out += [k for k in K if K[k] not in last and k in j.S["kept"]]   # (a save and its .sha256 are one)
        return out
    # -- who gets what
    def deal(s, j):
        J, S = j.J, j.S; [S["lease"].pop(p) for p in list(S["lease"]) if p not in j.P]; M = [m for m in j.live() if m.get("kit") and not m.get("guest") and not m.get("quiet") and not m.get("dying")]
        if J["closed"]: M = [m for m in M if m.get("ver") == "verified"]
        if not M or j.wait(): return
        C = S.get("crash", {}); T = sorted(j.todo(), key=lambda p: p in C); have = lambda m: [p for p, l in S["lease"].items() if l["m"] == m["label"]]; share = math.ceil((len(T) + sum(len(have(m)) for m in M)) / max(len(M), min(J["cards"], len(j.live()))))
        for m in sorted(M, key=lambda m: len(have(m))):
            h = have(m)
            while T and len(h) < share and (len(h) < 2 or sum(j.P[p]["w"] for p in h) * j.secs(m["gpu"]) < J["ahead_min"] * 60) and not (h and (T[0] in C or h[0] in C)): p = T.pop(0); S["lease"][p] = dict(m=m["label"], t=int(now())); h.append(p); m["hot"] = now()
        idle = [m for m in M if not have(m)]
        if idle and not T:   # the list is empty: take what others have not begun, first from the one that would be through last
            beg = lambda m: (m.get("q") or {}).get("begun") or {}; own = lambda m: [p for p in have(m) if p not in beg(m)]
            m = max(M, key=lambda m: bool(own(m)) * (1 + max(0, sum(j.P[p]["w"] for p in have(m)) * j.secs(m["gpu"]) - sum(beg(m).values())))); f = own(m)
            if f and not m.get("drop"): m["drop"] = f[-max(1, len(f) // (len(idle) + 1)):]; m["hot"] = now()
    def judge(s, j):   # much slower than its like, by the pieces themselves
        need = 3 * statistics.median([p["w"] for p in j.P.values()] or [1])   # (a few small pieces say nothing about a machine that does large ones)
        def rate(K):   # seconds for weight 1, over the last pieces: at least three, and as much work as three usual ones
            t = w = 0.
            for i, l in enumerate(reversed(K), 1):
                t += float(l[3]); w += j.P[l[1]]["w"]
                if i >= 3 and w >= need: return t / w
        for m in j.live():
            K = [l for l in j.done.values() if l[1] in j.P and l[6] == m["gpu"]]; a = rate([l for l in K if l[2] == m["label"]]); b = rate([l for l in K if l[2] != m["label"]][-60:])
            if a and b and b / a < j.J["slow"] and a - b > j.J["slow_s"] and not m.get("guest"): s.end(j, m, f"slow: {a:.0f} s a piece against {b:.0f}", 168)
        F = {}; [F.setdefault(l[2], float(l[3]) / j.P[l[1]]["w"]) for l in j.done.values() if l[1] in j.P]   # (each machine's first piece: what is compiled once is in it)
        for m in j.live():   # one that is still at its first, like an old Xeon that compiled for 87 minutes where its like had brought ten pieces
            O = [v for x, v in F.items() if x != m["label"]]; B = {p: t for p, t in ((m.get("q") or {}).get("begun") or {}).items() if p in j.P}
            if m.get("n") or m.get("guest") or len(O) < 2 or not B: continue
            p = max(B, key=B.get); a = B[p] / j.P[p]["w"]
            if B[p] > j.J["first_min"] * 60 and a > 3 * statistics.median(O) and a > 1.5 * max(O): s.end(j, m, f"slow: {B[p]:.0f} s at its first piece, others {statistics.median(O) * j.P[p]['w']:.0f}", 168)
    # -- renting
    def want(s, j):
        a = s.A.get(j.J.get("after"))   # ("after": another job's name: until all its pieces are done or in work)
        if j.wait() or j.S["fails"] >= 3 or a and any(p not in a.done and p not in a.S["out"] and p not in a.S["bad"] and p not in a.S["lease"] for p in a.P): return 0
        n = sum(1 for p in j.P if p not in j.done and p not in j.S["out"] and p not in j.S["bad"]); return min(j.J["cards"], n, int(j.left() / 1500) + 1) if n else 0
    def risk(s, j, g):
        """how much dearer a piece is on a bid than its hours, and how many new machines an hour of work needs: one that is taken away at any moment, after L minutes in the mean, each time costs its start and the
        piece in hand. L from the last day's lives of this kind, leaning on all kinds' where there are few, and on 20 minutes where there are none"""
        B = [(l[4], float(l[8]) / 60, l[12].startswith("outbid")) for l in table("lives.tsv") if now() - float(l[0]) < 86400 and l[6] not in ("None", "0") and float(l[8]) > 0] + [(m["gpu"], (now() - m["up"]) / 60, False) for x in s.A.values() for m in x.live() if m.get("bid") and m.get("up")]
        a = (20 + sum(b[1] for b in B)) / (1 + sum(b[2] for b in B)); G = [b for b in B if b[0] == g]; L = (a + sum(b[1] for b in G)) / (1 + sum(b[2] for b in G)); P = max(.1, j.secs(g) / 60)
        n = math.expm1(min(50, P / L)) * math.exp(min(50, j.J["start_min"] / L)); return n * L / P, n * 60 / P
    def pick(s, j):   # offers, on demand and to bid for, by the price of an hour's work: card, disk, traffic, over the card's speed, and for a bid what is lost when it is taken away (all files fetched again)
        J = {**j.J, "speed": {**SPEED, **j.J["speed"]}}; bad = {}; O = []; n = collections.Counter(m["gpu"] for m in j.live())
        for l in table("hosts.tsv"):
            if now() - int(l[0]) < float(l[2]) * 3600: bad[int(l[1])] = l[3]
        mine = {m["machine"] for x in s.A.values() for m in x.live()}
        Q = [(g, od) for g in J["gpu"] if n[g] < J["most"].get(g, 99) for od in ((True, False) if J["bids"] and j.S.get("lost", 0) < J["bid_lost"] else (True,))]
        with cf.ThreadPoolExecutor(4) as x: A = list(x.map(lambda q: V.offers(J, *q), Q))   # (a question takes a second, and there is one for each kind of card)
        for g in dict.fromkeys(q[0] for q in Q):
            k, starts = s.risk(j, g); gb = sum(f["size"] for f in J["files"]) / 1e9 + sum(v[1] for v in j.S["kept"].values()) / 1e9
            for od, o in [(q[1], o) for q, a in zip(Q, A) if q[0] == g for o in a]:
                if J["closed"] and o.get("verification") != "verified": continue
                if OLD.search((o.get("cpu_name") or "").strip()) or J["cpu"] and not re.search(J["cpu"], o.get("cpu_name") or "") or (o.get("geolocation") or "")[-2:] in J["not_in"] or o["machine_id"] in bad or o["machine_id"] in mine or now() - s.nope.get(o["id"], 0) < 900 or (o.get("duration") or 1e9) < 7200: continue
                bid = None if od else math.ceil(o["min_bid"] * J["over"] * 1000) / 1000; h = (o["dph_base"] if od else bid) + (o.get("storage_cost") or 0) * J["disk"] / 730
                v = J["speed"].get(g, 1)
                if (bid or h) <= min(J["max_bid"], J["max_per_speed"] * v): O.append(((h / v + J["gb_hour"] * o["inet_down_cost"]) * (1 if od else k) + (0 if od else starts * gb * o["inet_down_cost"] / v), h, bid, o))   # (gb_hour: what a card of speed 1 fetches in an hour)
        best = min((x[0] for x in O if x[2] is None), default=1e9); return sorted((x for x in O if x[2] is None or x[0] < J["bid_under"] * best), key=lambda x: x[0])   # (a bid must be worth its trouble)
    def money(s, j): G = [x for x in s.A.values() if x.J["group"] == j.J["group"]]; return min(j.J["dollars"] - j.spent(), j.J["group_dollars"] - sum(x.spent() for x in G) if j.J["group"] and j.J["group_dollars"] else 1e9)   # what is left for it: its own, and its group's
    def turn(s, j): return j.J["rank"] + (100 if j.J["group"] == "read" and len(j.P) > 2 and any(not m.get("guest") for m in j.live()) else 0)   # whose turn it is to rent: by rank, but a reading's second and further cards come after every other job, so that a strip that lies ready is inked first; not the second card of a first look at a scroll (a list of two pieces: all the rest of its reading waits for both). One order for all: a rule for pairs of jobs alone could have three wait for each other
    def lack(s, j): live = lambda x: len([m for m in x.live() if not m.get("guest")]); n = s.want(j) - live(j); return min(n, j.J["group_cards"] - sum(live(x) for x in s.A.values() if x.J["group"] == j.J["group"])) if j.J["group"] else n   # cards it should have and has not
    def rent(s, j, L):
        J, S = j.J, j.S; left = s.money(j); t = now()
        if s.lack(j) <= 0 or t < S["wait"]: return
        if left < .1: S["wait"] = t + 600; return say(j.n, f"the money is used up: ${j.spent():.2f} of ${J['dollars']:.2f}", f"or the ${J['group_dollars']:.2f} of its group" if J["group_dollars"] else "")
        if u := s.unseen(j): S["wait"] = t + 5; u != S.get("unseen") and say(j.n, "no new machine before these are looked at:", u[:300]); S["unseen"] = u; return
        S["unseen"] = ""
        I = {i["id"] for i in L}; all_ = sum(i.get("dph_total") or 0 for i in L if (i.get("label") or "").startswith(PRE)) + sum(m["dph"] for x in s.A.values() for m in x.live() if not m.get("guest") and m["id"] not in I)   # (and what was rented since the list came)
        b = next((x.n for x in s.A.values() if s.turn(x) < s.turn(j) and s.lack(x) > 0 and s.money(x) >= .1 and not x.S.get("unseen") and t - x.S.get("none", 0) > 600 and (all_ + x.S.get("over", 0) <= limit() or t - x.S.get("short", 0) < HOLD)), "")   # (who finds nothing to rent holds up nobody; who is too dear for what is left of the hour - over, its cheapest card - does so for 40 minutes: else cheaper ones behind it take each bit of room that comes free)
        if b != S.get("behind", ""): S["behind"] = b; b and say(j.n, "waits until", b, "has its cards")
        if b: S["wait"] = t + 20; return
        if S.get("over") and t - S.get("asked", 0) < 600 and all_ + S["over"] > min(J["price_max"], limit()): S["wait"] = t + 20; return   # (its cheapest card did not fit a few minutes ago, and there is no more room now: the market is not asked again)
        S["asked"] = t; O = s.pick(j); O = [x for x in O if x[0] <= 1.3 * O[0][0]]; F = [x for x in O if all_ + x[1] <= min(J["price_max"], limit())]; h = min((x[1] for x in O), default=0); S["over"] = 0 if F else h; S["short"] = S.get("short") or t if O and not F else 0   # (one that fits into the hour, but none whose work costs much more than the best's)
        if O and not F: S["wait"] = t + min(120, 2 * s.gap); S["none"] = t if all_ + h <= limit() else 0; q = t - S.get("dear", 0) > 900; S["dear"] = t if q else S["dear"]; return q and say(j.n, f"no new machine: ours would cost ${all_ + h:.2f} an hour")
        for q in {f["store"] for f in J["files"] if f.get("store")} if F else ():   # (a card was once rented for a package that nobody had sent)
            try: ST.link(q)
            except OSError as e: S["wait"] = t + 120; S["none"] = t; w = f"no new machine: {str(e)[:200]}"; w != S.get("lacks") and say(j.n, w); S["lacks"] = w; return
        S["lacks"] = ""
        n, k, seen = min(s.lack(j), J["at_once"]), 0, set()
        for w, h, bid, o in F[:n + 2]:   # (up to at_once from one list of offers: fifty cards one by one took ten minutes)
            if o["machine_id"] in seen or all_ + h > min(J["price_max"], limit()): continue
            S["seq"] += 1; l = f"{PRE}{j.n}-{S['seq']}"; m = dict(label=l, rent=t, gpu=o["gpu_name"], machine=o["machine_id"], ver=o.get("verification"), bid=bid, dph=h, dead=s.dead(j), id=0, stood=[round(o["min_bid"], 3), 0]); j.save()
            try: m["id"] = V.rent(o, J, l, bid, min(m["dead"], t + 1800))   # (half an hour if we never come to speak with it)
            except OSError as e: s.nope[o["id"]] = t; say(j.n, "not to be had:", o["id"], str(e)[:120]); continue
            if m["id"]: S["m"][l] = m; j.save(); m["stood"][1] = (s.safe(V.stands, m["machine"]) or [0, 0])[1]; k += 1; all_ += h; seen.add(o["machine_id"]); say(j.n, l, "rented:", m["id"], o["gpu_name"], f"{'bid ' + str(bid) if bid else 'ON DEMAND'}, ${h:.3f}/h with disk, traffic ${o['inet_down_cost'] * 1000:.1f}/TB, {o.get('geolocation')}, machine {o['machine_id']}")
            if k >= n: return
        if k: return
        S["wait"] = t + 120; S["none"] = t; say(j.n, "nothing to rent now" if not O else "three offers failed")
    def dead(s, j): r = sum(m["dph"] for m in j.live() if not m.get("guest")) or .3; t = now() + max(600, s.money(j) / r * 3600); return min(t, j.end or t, now() + 48 * 3600)   # (the money's end or the job's, whichever comes first: it holds without us, too)
    def safe(s, f, *a):
        try: return f(*a)
        except Exception as e: say("fault in", getattr(f, "__name__", f), f"{type(e).__name__}: {e}"[:300]); return None
    # -- one round
    def round(s):
        for n in os.listdir(D + "/jobs"):
            if n not in s.A and os.path.exists(f"{D}/jobs/{n}/pieces.txt"): s.A[n] = Job(n)
        for j in s.A.values():
            if j.k != j.stamps():
                S, O = j.S, list(j.P); j.__init__(j.n); j.S = S; S["wait"] = S["over"] = 0; say(j.n, "read again")
                if [p for p in O if p in j.P] != [p for p in j.P if p in set(O)]:   # its pieces stand in another order: what the machines have not begun comes back and is dealt anew
                    for m in j.live():
                        if not m.get("guest"): m["drop"] = [p for p, l in S["lease"].items() if l["m"] == m["label"] and p not in ((m.get("q") or {}).get("begun") or {})]
            w = j.d + "/order"
            if not os.path.exists(w): continue
            try: os.replace(w, w + ".now")
            except OSError: continue   # (just being written: next round)
            for c in open(w + ".now").read().split("\n"):
              if not c.strip(): continue
              say(j.n, "told:", c)
              if c.startswith("drop "): [s.end(j, m, "given back by hand") for m in j.live() if m["label"] == c.split()[1]]; continue
              if c.startswith("guest "): _, l, h, q = c.split(); j.S["m"][l] = dict(label=l, id=l, rent=now(), up=now(), gpu="guest", machine=0, bid=0, dph=0, dead=0, guest=True, ssh=[h, int(q)]); continue
              if c == "again": S = j.S; [S["tries"].pop(p, None) for p in S["bad"]]; S.update(bad={}, fails=0, wait=0); s.safe(s.resync, j); continue
              j.S["paused"] = "" if c == "resume" else c; j.S["fails"] = 0 if c == "resume" else j.S["fails"]; [s.end(j, m, "stopped by hand") for m in j.live() if c == "stop"]
        try: L = V.list()
        except OSError as e:
            if not s.t.get("off"): say("vast does not answer, or we are off the net:", e)
            s.t["off"] = 1
            for j in s.A.values():
                for m in j.live(): m["quiet"] = 0   # (nobody is called silent while we cannot hear)
            return
        if now() - s.last > 240:   # (we slept: nobody was silent, we were deaf)
            for j in s.A.values():
                for m in j.live(): m["quiet"] = 0
        s.t["off"] = 0; s.last = now(); I = {i["id"]: i for i in L}
        for i in L:   # ours by its name, but in nobody's book: adopted if the job is known (we fell between renting and writing), else given back
            l = i.get("label") or ""
            if not l.startswith(PRE) or any(m["id"] == i["id"] and not m.get("gone") for j in s.A.values() for m in j.live()): continue
            j = s.A.get(l[len(PRE):].rsplit("-", 1)[0])
            if j and l not in j.S["m"]: j.S["m"][l] = dict(label=l, rent=i.get("start_date") or now(), gpu=i["gpu_name"], machine=i["machine_id"], bid=i.get("dph_base"), dph=i["dph_total"], dead=s.dead(j), id=i["id"]); say(j.n, l, "found again:", i["id"])
            elif now() - (i.get("start_date") or 0) > 300: say("nobody's machine, given back:", l, i["id"]); s.safe(V.destroy, i["id"])
        z = traffic(s.A.values())[0]; d = [sum(i.get("dph_total") or 0 for i in L if (i.get("label") or "").startswith(PRE) == k) for k in (True, False)]; REST[0] = d[1] + (.25 * d[0] if z is None else max(0, z))   # (not measured yet: a quarter of the machines' price, as it mostly is)
        W = [(j, m) for j in s.A.values() for m in j.live()]
        for j, m in W:
            m["dead"] = s.dead(j); m["ver"] = I[m["id"]].get("verification") if m["id"] in I else next((i.get("verification") for i in L if i.get("label") == m["label"]), m.get("ver"))
            for i in L if m.get("guest") else ():   # a home line's address changes: the machine is known by its name at vast, and proves itself by its host key
                a = [(i.get("public_ipaddr") or "").strip(), (i.get("ports") or {}).get("22/tcp", [{}])[0].get("HostPort")]
                if i.get("label") == m["label"] and a[0] and a[1] and [a[0], int(a[1])] != m["ssh"]: m["ssh"] = [a[0], int(a[1])]; say(j.n, m["label"], "has another address now")
        for j, m in W:   # (one that answers slowly holds up nobody else: it is left to its own thread)
            if m["label"] not in s.fly or s.fly[m["label"]].done(): s.fly[m["label"]] = s.pool.submit(s.safe, s.look, j, m, I.get(m["id"]))
        cf.wait([s.fly[m["label"]] for j, m in W if not m.get("quiet")], timeout=8); s.once("count", s.count, 8); s.once("name", s.name, 8); s.old and now() - s.t.get("washed", 0) > s.gap and s.once("wash", s.wash, 0)   # (the store may take minutes over a call: nobody waits for it)
        for j in s.A.values():
            s.judge(j)
            with MU: s.safe(s.deal, j)
            for m in j.live():   # nothing left for it: give it back
                if any(l["m"] == m["label"] for l in j.S["lease"].values()): m.pop("free", None)
                elif j.J["linger"] and not j.wait() and now() - m.setdefault("free", now()) < j.J["linger"] * 60: continue   # (more pieces are to come, as soon as somebody has looked at the first)
                if m.get("ready") and not m.get("guest") and not any(l["m"] == m["label"] for l in j.S["lease"].values()) and not (m.get("waits") or m.get("ack")) and (not j.todo() or j.wait()) and not m.get("drop"):
                    q = s.safe(SH.talk, m, s.word(j, m)); q is not None and not q.get("ship") and not q.get("lease") and s.end(j, m, "done")
            if s.money(j) < 0: [s.end(j, m, "the money is used up") for m in j.live() if not m.get("guest")]
            if j.end and now() > j.end: [s.end(j, m, "past the job's end") for m in j.live() if not m.get("guest")]
            s.safe(s.rent, j, L); j.save()
        s.safe(s.verified)
    def verified(s):   # verified.tsv, for other programs at home that need a trusted host for something small: label, vast's number, address, port, the latest end it has now
        T = "".join("\t".join(map(str, (m["label"], m["id"], *m["ssh"][:2], int(m["dead"])))) + "\n" for j in s.A.values() for m in j.live() if m.get("ver") == "verified" and m.get("ready") and m.get("ssh") and not m.get("quiet") and not m.get("guest"))
        if T != s.t.get("ver"):
            with open(D + "/verified.t", "w", newline="\n") as g: g.write(T)
            os.replace(D + "/verified.t", D + "/verified.tsv"); s.t["ver"] = T
    def room(s):
        u = ST.used(); f = u > ST.full
        if f and not s.t.get("full"): say(f"THE STORE IS FULL: {u / 1e9:.0f} GB of {ST.full / 1e9:.0f}; nothing more is taken in until something is moved on (spot.py store, moved)")
        n = not f and u > .9 * ST.full   # (told in time, not when results already wait)
        if n and not s.t.get("near"): say(f"THE STORE IS NEARLY FULL: {u / 1e9:.0f} GB of {ST.full / 1e9:.0f}")
        s.t["near"] = n or f
        if s.t.get("full") and not f: say(f"the store takes in again: {u / 1e9:.0f} GB of {ST.full / 1e9:.0f}")
        s.t["full"] = f
    def prices(s):   # once an hour: what cards stand at (a few MB through the line at home)
        for g, ram in (("RTX 5090", 48), ("RTX 5090", 100), ("RTX 5080", 30), ("RTX 5070 Ti", 30), ("RTX 5060 Ti", 30), ("RTX 4090", 30), ("RTX 4080S", 30), ("RTX 4070S Ti", 30), ("RTX 3090", 30)):
            for od in (False, True): O = sorted((o["dph_base"] if od else o["min_bid"]) for o in V.offers({**DEF, "ram": ram, "cores": 8}, g, od)); line("prices.tsv", int(now()), g, ram, "on-demand" if od else "bid", len(O), *[f"{x:.3f}" for x in O[:5]])
    def go(s, minutes=1e9):
        for j in s.A.values():
            for m in j.live(): m["asked"] = {}   # (what it was given links for, or what the store had already, may have been lost with the coordinator before this one)
        end = now() + minutes * 60; say("coordinator begins:", {n: f"{len(j.done)} of {len(j.P)}" for n, j in s.A.items()})
        while now() < end and not s.stop:
            t = now(); s.safe(s.round)
            if t - s.t.get("prices", 0) > 3600: s.t["prices"] = t; s.pool.submit(s.safe, s.prices)
            if t - s.t.get("room", 0) > (60 if s.t.get("full") else 600): s.t["room"] = t; s.once("room", s.room, 0)
            if t - s.t.get("moved", 0) > 3600: s.t["moved"] = t; [s.pool.submit(s.safe, moved, j.n, j.J["home"]) for j in s.A.values() if j.J.get("home")]
            M = [m for j in s.A.values() for m in j.live()]; time.sleep(max(0, (float(os.environ.get("SPOT_FAST", 6)) if any(not m.get("ready") for m in M) else s.beat * (.4 if any(now() - m.get("hot", 0) < 90 for m in M) else 1)) - (now() - t)))
            with LL: d, LINE[:] = list(LINE), [0, 0]
            f = D + "/line.json"; L = [x for x in read(f, []) if t - x[0] < 7200]; L = L[:-1] + [[L[-1][0], L[-1][1] + d[0], L[-1][2] + d[1]]] if L and t - L[-1][0] < 300 else L + [[t, *d]]; json.dump(L, open(f, "w"))
def lock():
    f = open(D + "/lock", "a+")
    try:
        if os.name == "nt": import msvcrt; f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else: import fcntl; fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: raise SystemExit("a coordinator runs already")
    return f
def show(N=()):
    shut = []
    for j in jobs():
        if (j.n not in N if N and N != ["all"] else not N and not j.live() and (j.S["paused"] == "stop" or not j.todo() or 0 < j.end < now())): shut.append(j); continue
        L = list(j.done.values()); t = now(); r = [l for l in L if t - int(l[0]) < 7200]; a = j.live(); S = j.S; h = min(2, (t - int(r[0][0]) + float(r[0][3])) / 3600) if r else 0; pace = len(r) / h if r else 0
        n = len(j.P) - len(L) - len(S["bad"]) - len(S["out"]); w = lambda N: sum(j.P[p]["w"] for p in N if p in j.P); v = w(l[1] for l in r) / h if r else 0; u = w(set(j.P) - set(j.done) - set(S["bad"]) - set(S["out"])); g = w({*j.done, *S["out"]})   # (what is left goes by the work in the pieces, the third column, not by their number: the large ones often come first)
        d = collections.Counter(m["gone"].split(":")[0] for m in S["m"].values() if m.get("gone")); c = j.spent()
        print(f"{j.n}: {len(L)} of {len(j.P)} pieces done, " + (f"{len(S['out'])} more in the store without a name yet, " if S["out"] else "") + f"{len(S['lease'])} out, {len(S['bad'])} bad; {pace:.1f} an hour" + (f", {u / v:.1f} h left" if v and n > 0 else "") + f"; ${c:.2f} of ${j.J['dollars']:.2f}" + (f", ${c / len(L):.3f} a piece" if L else "") + (f", by the work done about ${c * (g + u) / g:.2f} at the end" if n > 0 and len(L) > 9 and g > .2 * (g + u) else "") + (f"; ended: {dict(d)}" if d else "") + (f"; {len(S['kept'])} kept files, {sum(v[1] for v in S['kept'].values()) / 1e9:.1f} GB" if S["kept"] else "") + (f"; PAUSED: {S['paused']}" if S["paused"] else ""))
        for m in a: q = m.get("q") or {}; print(f"  {m['label']} {m['id']} {m['gpu']} ${m['dph']:.3f}/h, {(t - m['rent']) / 60:.0f} min, {'quiet ' + str(round(t - m['quiet'])) + ' s' if m.get('quiet') else q.get('stage') or 'loading'}, card {q.get('gpu')} %, {m.get('n', 0)} done, in work {list((q.get('begun') or {}).items())[:2]}, ${j.cost(m):.2f}, until {time.strftime('%d %H:%M', time.gmtime(m['dead']))} UTC")
        for p, w in list(S["bad"].items())[:5]: print("  bad:", p, w[:150])
    N or print(f"{len(shut)} jobs are through or stopped, ${sum(j.spent() for j in shut):.2f} (spot.py show all)")
def costs():
    B = collections.defaultdict(float)
    for r in V.bill(6): B[r["source"].split("-")[-1]] += r["amount"]
    A = collections.defaultdict(lambda: [0, 0., 0., 0., collections.Counter()])
    for l in table("lives.tsv"): a = A[(l[1], l[4])]; a[0] += 1; a[1] += float(l[8]) / 3600; a[2] += float(l[9]) / 3600; a[3] += B.get(l[3], float(l[11])); a[4][l[12].split(":")[0]] += 1
    for (n, g), a in A.items(): print(f"{n} {g}: {a[0]} machines, {a[1]:.1f} h up, {a[2]:.1f} h of counted work, ${a[3]:.2f} by the bill: ${a[3] / a[1] if a[1] else 0:.3f} an hour up, ${a[3] / a[2] if a[2] else 0:.3f} an hour of work; ended: {dict(a[4])}")
def store():
    A = {j.n: j for j in jobs()}; B = collections.defaultdict(list)
    for p, f in ST.tree(ages=True).items(): B["/".join(p.split("/")[:2])].append(f)
    for k, L in sorted(B.items()):
        j = A.get(k.split("/")[0]); idle = not j or all(p in j.done or p in j.S["bad"] for p in j.P); old = min(f[2] for f in L); print(f"{k}: {len(L)} files, {sum(f[1] for f in L) / 1e9:.2f} GB, the newest {old:.1f} days old" + ("   NO JOB NEEDS IT" if idle and not k.startswith("pkg/") and old > 3 else ""))
    print(f"in all {ST.used() / 1e9:.1f} GB of {ST.full / 1e9:.0f} (what was wiped is still counted for a while)")
def clean(hours=24):   # objects that no path names any more (a clean-up that failed, a file written over): paid for, seen nowhere. The young ones may be on their way in
    L = ST.held(); K = {f[0] for f in ST.tree().values()} | nameless()
    assert any(o["fileOid"] in K for o in L); O = [o for o in L if o["fileOid"] not in K and now() - stamp(o["pushedAt"]) > hours * 3600]
    for i in range(0, len(O), 50): ST.wipe([o["fileOid"] for o in O[i:i + 50]])
    print(f"{len(O)} objects without a name taken out, {sum(o['size'] for o in O) / 1e9:.2f} GB")
def moved(n, url):
    def part(u, a, b):
        with urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "python"}), timeout=60) as r: return r.read(), int(r.headers["Content-Range"].split("/")[1])
    out = []
    for p, (o, z, _) in ST.tree(n + "/out").items():
        try: l = ST.link(p); u = url.rstrip("/") + "/" + p.split("/")[-1]; same = all(x[0] == y[0] and x[1] == y[1] == z for a in (0, z // 2, max(0, z - 65536)) for b in [min(z, a + 65536)] for y, x in [(part(u, a, b), part(l, a, b))])
        except OSError: same = False
        if same: out.append((p, o))
    for i in range(0, len(out), 50): ST.commit([], [p for p, o in out[i:i + 50]]); ST.wipe([o for p, o in out[i:i + 50]])
    if out: say(n, len(out), "results lie at their own place, the same bytes: taken out of the store")
def gate(J, L):   # may these lines enter the job's list? A command of yours says so, for the job ("gate") or for all jobs of its group (settings.json, "gate": {GROUP: COMMAND}); it gets the job's name and, on its standard input, the new and the changed lines. Any answer but 0 keeps them out
    c = J.get("gate") or rentset.C.get("gate", {}).get(J.get("group", ""))
    if c and L:
        q = subprocess.run([*(c if isinstance(c, list) else c.split()), J["name"]], input="\n".join(L) + "\n", capture_output=True, text=True, encoding="utf8"); t = (q.stdout + q.stderr).strip(); say(J["name"], "gate:", "refused:" if q.returncode else "passed:", t[-300:])
        if q.returncode: raise SystemExit(f"{J['name']}: the gate refuses these pieces, nothing is entered: {t}")
def add(f, pieces=None):
    J = json.load(open(f)); n = J["name"]; assert re.fullmatch(r"[a-z0-9]+", n), "a job's name: small letters and digits"; d = f"{D}/jobs/{n}"; os.makedirs(d, exist_ok=True); assert J.get("each") or J.get("serve"); assert J.get("end"), "a job has an end time"
    for x in J.get("files", []): assert x.get("sha256") and x.get("size") and (x.get("store") or x.get("url")), f"no hash or size: {x}"; assert x.get("to") or x.get("unpack"), f"where does it go? \"to\" or \"unpack\" is missing: {x.get('store') or x.get('url')}"
    O = read(d + "/job.json", {}); K = {k: v for k, v in O.items() if k not in J}; J = {**K, **J}   # (a limit that somebody set in the job itself and that the new file does not name stays)
    for t, L in (("stays as it was", [f"{k} {v}" for k, v in K.items()]), ("changed", [f"{k} {str(O[k])[:60]} -> {str(J[k])[:60]}" for k in O if k in J and J[k] != O[k]])): L and print(n, t + ":", "; ".join(L))
    write(d + "/job.json", J)
    if pieces:
        old = {l[0] for l in table(f"jobs/{n}/pieces.txt")}; L = [l.rstrip("\n") for l in open(pieces, encoding="utf8") if l.strip()]
        for l in L: assert re.fullmatch(r"[A-Za-z0-9][\w.-]*", l.split("\t")[0]), "a piece's name: " + l[:50]
        L = [l for l in L if l.split("\t")[0] not in old]; gate(J, L)
        with open(d + "/pieces.txt", "a", encoding="utf8", newline="\n") as g: g.writelines(l + "\n" for l in L)
    print(n, len(table(f"jobs/{n}/pieces.txt")), "pieces")
def relist(n, f):   # the file is the job's list from now on: its order, its lines, and no others
    L = [l.rstrip("\n") for l in open(f, encoding="utf8") if l.strip()]; N = [l.split("\t")[0] for l in L]; assert len(set(N)) == len(N), "a name stands there twice"; g = f"{D}/jobs/{n}/pieces.txt"
    for l in L: assert re.fullmatch(r"[A-Za-z0-9][\w.-]*", l.split("\t")[0]), "a piece's name: " + l[:50]; len(l.split("\t")) > 1 and json.loads(l.split("\t")[1])
    O = {l.split("\t")[0]: l.rstrip("\n") for l in open(g, encoding="utf8") if l.strip()}
    gate({"name": n, **read(f"{D}/jobs/{n}/job.json", {})}, [l for x, l in zip(N, L) if O.get(x) != l])
    with open(g + ".t", "w", encoding="utf8", newline="\n") as h: h.writelines(l + "\n" for l in L)
    os.replace(g + ".t", g); print(n, len(L), "pieces; new:", [x for x in N if x not in O], "changed:", [x for x, l in zip(N, L) if x in O and O[x] != l], "off:", [x for x in O if x not in N])
def take(n, pat):
    f = f"{D}/jobs/{n}/pieces.txt"; L = [l for l in open(f, encoding="utf8") if l.strip()]; out = [l for l in L if re.search(pat, l.split("\t")[0].strip())]; stay = [l for l in L if l not in set(out)]
    with open(f"{D}/jobs/{n}/taken.txt", "a", encoding="utf8", newline="\n") as g: g.writelines(out)
    with open(f + ".t", "w", encoding="utf8", newline="\n") as g: g.writelines(stay)
    os.replace(f + ".t", f); print(n, len(out), "taken off,", len(stay), "stay")
def main(a):
    c = a[0] if a else ""; os.makedirs(D + "/jobs", exist_ok=True)
    if c == "add": add(*a[1:3])
    elif c == "list": relist(*a[1:3])
    elif c == "run": k = lock(); ST.mine = True; Run().go(*map(float, a[1:2]))
    elif c == "show": show(a[1:])
    elif c in ("pause", "resume", "again", "stop", "guest", "drop"): open(f"{D}/jobs/{a[1]}/order", "a").write(" ".join([c, *a[2:]]) + "\n"); print("told; the coordinator does it within a minute")
    elif c == "offers":
        R, j = Run(), Job(a[1]); print("a piece on a bid costs so many times its hours:", {g: round(R.risk(j, g)[0], 2) for g in j.J["gpu"]})
        for w, h, bid, o in R.pick(j)[:12]: print(f"{o['id']} {o['gpu_name']} {'bid ' + str(bid) if bid else 'on demand'} ${h:.3f}/h with disk, ${w:.3f} an hour's work, in ${o['inet_down_cost'] * 1000:.1f}/TB, {o['inet_down']:.0f} Mbit/s, {o['cpu_cores_effective']:.0f} cores ({(o.get('cpu_name') or '?').strip()}), {o['cpu_ram'] / 1000:.0f} GB, rel {o['reliability2']:.3f}, {o.get('geolocation')}, machine {o['machine_id']}")
    elif c == "limit":
        if a[1:]: open(D + "/limit", "w").write(" ".join(str(float(x)) for x in a[1:3]))
        l = limits(); print(f"no new machine if ours would then cost over ${l[0]:.2f} an hour in all" + (f", or all machines of the account and the traffic of the last hour over ${l[1]:.2f} together" if l[1] < 1e9 else ""))
    elif c == "pace": pace()
    elif c == "costs": costs()
    elif c == "clean": clean(*map(float, a[1:]))
    elif c == "store":
        if a[1:]: [float(x) for x in a[1::2]]; [stamp(x) for x in a[2::2]]; open(D + "/room", "w").write(" ".join(a[1:]))
        store()
    elif c == "links": X = below(a[1])[0]; print(json.dumps([dict(path=p, sha256=f[0], size=f[1], url=u) for (p, f), u in zip(X.items(), ST.links([(p, *f[:2]) for p, f in X.items()]))]))
    elif c == "moved": moved(*a[1:3])
    elif c == "take": take(*a[1:3])
    elif c == "look":
        bad = 0; on = machine(a.pop(1)[3:]) if a[1][:3] == "on=" else None
        for x in a[1:]:
            on and closed(x, *(q[0] for q in (own(Job(x)) if os.path.exists(f"{D}/jobs/{x}/pieces.txt") else []))) and sure(on, x)
            F = own(Job(x)) if os.path.exists(f"{D}/jobs/{x}/pieces.txt") else [(x, spotw.sha(x), x)] if os.path.isfile(x) else [(p, f[0], None) for p, f in below(x)[0].items()]; C = looked(); assert F, "nothing there: " + x
            H = {p: v[0] for d in {os.path.dirname(q[0]) for q in F if not q[2]} for p, v in below(d)[0].items()}   # (clean, but never sent: a card was once rented for it)
            for q in list(F): q[2] or H.get(q[0]) == q[1] or (F.remove(q), print(q[0], "IS NOT IN THE STORE" if q[0] not in H else "HAS OTHER BYTES in the store", flush=True), bad := 1)
            for q in F:
                w = "CLEAN" if C.get(q[1]) == "CLEAN" else look([q], on if not q[2] else None)[q[0]]; bad |= w != "CLEAN"; print(q[0], "CLEAN" if w == "CLEAN" else "REFUSED: " + w, flush=True)
        sys.exit(bad)
    elif c == "put":
        f, p = a[1], a[2].strip("/"); g = D + "/put-" + os.path.basename(p)
        if a[3:] == ["clean"]: R = names([], "--clean", g, f); w = R[g]; f = g
        else: w = names([(f, f)])[f]
        h, n = spotw.sha(f), os.path.getsize(f); line("looked.tsv", time.strftime("%dT%H:%M", time.gmtime()), h, w, p)
        if w == "CLEAN": u = ST.lfs([(h, n)])[h]; k = spotw.send(f, u) if u else []; assert ST.whole(h, n, u, k), "it did not arrive"; ST.commit([(p, h, n)]); print(json.dumps(dict(store=p, sha256=h, size=n)))
        os.path.exists(g) and os.remove(g); w == "CLEAN" or sys.exit("REFUSED: " + w)
    elif c == "up": up(*a[1:])
    elif c == "give": give(*a[1:5])
    else: print(__doc__)
def room():   # bytes that the store may hold: 200 GB, or what D/room says ("GB [until [GB until ..]]"): the first whose time is not over
    try: w = open(D + "/room").read().split() + ["2100-01-01T00:00Z"]
    except OSError: return 200e9
    return next((float(g) * 1e9 for g, e in zip(w[::2], w[1::2]) if now() < stamp(e)), 200e9)
def stamp(s): return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
def pace():
    """what an hour costs just now: all machines of the account, and beside them the traffic, which no price of a machine holds (a fifth on top is usual where whole scans are read)"""
    t = now(); L = V.list(); d = sum(m.get("dph_total") or 0 for m in L); z, a = traffic(jobs())
    print(f"{len(L)} machines on the account, ${d:.2f} an hour" + (f"; traffic of the jobs here in the last {a / 60:.0f} min ${z:.2f} an hour; together ${d + z:.2f}" if z is not None else "; the traffic is told from the second call on, ten minutes later"))
    H = [x for x in read(D + "/line.json", []) if t - x[0] < 3600]; H and t - H[0][0] > 200 and print(f"the line at home, by the coordinator: {sum(x[1] for x in H) / (t - H[0][0]) * 3.6e-3:.1f} MB an hour down, {sum(x[2] for x in H) / (t - H[0][0]) * 3.6e-3:.1f} up")
def traffic(J):   # $ an hour of the jobs' traffic over the last hour, and the seconds it was measured over; pace.json keeps what it had come to every few minutes
    t, f, T = now(), D + "/pace.json", 0
    for j in J:
        for m in list(j.S["m"].values()): T += 0 if m.get("guest") else ((m.get("rx") or 0) * m.get("dn", 0) + (m.get("tx") or 0) * m.get("upc", 0)) / 1e9
    O = [x for x in read(f, []) if t - x[0] < 3600]
    if not O or t - O[-1][0] > 120: write(f, O + [[t, T]])
    return ((T - O[0][1]) / (t - O[0][0]) * 3600, t - O[0][0]) if O and t - O[0][0] > 600 else (None, 0)
REST = [0]   # $ an hour beside the tool's machines: the account's other machines and the traffic (the coordinator's rounds tell it)
def limits(): f = D + "/limit"; a = [float(x) for x in open(f).read().split()] if os.path.exists(f) else []; return (a + [1e9, 1e9])[:2] if a else [1e9, 1e9]
def limit(): a, b = limits(); return min(a, b - REST[0])   # ($ an hour for all of the tool's machines together, whatever a job's own price_max says: no new one goes over it. The second is for everything the account pays in an hour, traffic too)
def machine(label): return dict(label=label, id=label.replace(":", "-"), guest=True, ssh=label.split(":")) if ":" in label else next(m for j in jobs() for m in j.live() if m["label"] == label)
def there(m, code, arg, d, t):   # a bit of Python on a machine with our worker's functions as w and d from its stdin: nothing of ours need lie there
    c, o = SH.run(m, "SPOT_ROOT=/root/.spot python3 -c 'import sys,json,types; d=json.load(sys.stdin); w=types.ModuleType(\"spotw\"); w.__file__=\"/root/.spot/spotw.py\"; exec(d[\"w\"],w.__dict__); " + code + f"' '{arg}'", json.dumps(dict(d, w=open(H + "/spotw.py", encoding="utf8").read())).encode(), t); assert not c, f"{m['label']}: code {c}: {o[-300:]!r}"; return o
def below(prefix):   # what the store holds there: a folder, or the files of a folder whose names begin so
    prefix = prefix.strip("/"); C = coming(); X = {**ST.tree(prefix), **{p: f for p, f in C.items() if (p + "/").startswith(prefix + "/")}}; up = prefix if X else prefix.rpartition("/")[0]; return X or {p: f for p, f in {**ST.tree(up), **C}.items() if p.startswith(prefix)}, up
def give(prefix, label, to, how=""):   # how "unpack": tars, opened in that folder; the job's own worker then takes them as fetched
    assert ":" not in to, f"{to}: Git Bash turned the folder into one of Windows; MSYS_NO_PATHCONV=1 before the command"
    X, up = below(prefix)
    closed(prefix, *X) and sure(machine(label), prefix)
    F = [dict(url=u, sha256=f[0], size=f[1], **({"unpack": "/" + to.strip("/")} if how == "unpack" else {"to": "/" + to.strip("/") + "/" + p[len(up):].strip("/"), "here": 1})) for (p, f), u in zip(X.items(), ST.links([(p, f[0], f[1]) for p, f in X.items()]))]; assert F, "nothing there"
    C = looked(); no = [p for p, f in X.items() if re.search(r"(^|/)pkg/", p) and C.get(f[0]) != "CLEAN"]; assert not no, f"not looked at yet, or refused (spot.py look): {no[:5]}"
    print(there(machine(label), "w.os.makedirs(w.p(\"dl\"),exist_ok=True); [(print(f.get(\"to\") or f[\"unpack\"],f[\"size\"],\"fetched\" if w.fetch(f) else \"was there\"), \"unpack\" in f and w.os.path.isdir(\"/root/spot/dl\") and open(\"/root/spot/dl/\"+f[\"sha256\"][:16]+\".ok\",\"w\").close()) for f in d[\"F\"]]", "", dict(F=F), 3600).decode())
def up(label, *a):   # FILE PATH [FILE PATH ..]; a FILE that ends with / is a folder: all in it, below PATH. One change of the store's list for all
    assert a and len(a) % 2 == 0, "spot.py up MACHINE FILE PATH [FILE PATH ..]"; m = machine(label); W = [("/" + f.lstrip("/"), p.strip("/")) for f, p in zip(a[::2], a[1::2])]
    X = json.loads(there(m, "print(json.dumps([[g,p+\"/\"+g[len(f):] if f[-1]==\"/\" else p,w.sha(g),w.os.path.getsize(g)] for f,p in d[\"W\"] for g in (sorted(w.os.path.join(r,n) for r,_,N in w.os.walk(f) for n in N) if f[-1]==\"/\" else [f])]))", "", dict(W=W), 1800)); assert X, f"{label} has nothing there"
    for i in range(0, len(X), 50):
        Y = X[i:i + 50]; U = ST.lfs(list({(h, n) for _, _, h, n in Y})); O = json.loads(there(m, "print(json.dumps([w.send(f,u) if u else [] for f,u in d[\"F\"]]))", "", dict(F=[(f, U[h]) for f, _, h, n in Y]), 3400))
        for (f, _, h, n), o in zip(Y, O): assert ST.whole(h, n, U[h], o), f"{f} did not arrive"
    ST.commit([(p, h, n) for _, p, h, n in X]); [print(json.dumps(dict(store=p, sha256=h, size=n))) for _, p, h, n in X]
if __name__ == "__main__": main(sys.argv[1:])
