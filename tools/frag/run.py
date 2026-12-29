"""run.py NAME...: on a rented machine, for each scan: the CT, the papyrus mask, WSM v3's tiles at full resolution on two grids half a tile apart (the first grid of all scans comes first), the CT's sheet directions; all but the CT to the private
HF repo (NAME/wsm0, NAME/wsm78: uw keep's zarr, by the grid's shift; NAME/ctdir; NAME/papyrus.mask). Goes on where the repo stands."""
import os, sys, time, threading, queue, subprocess, json, concurrent.futures as F
sys.path.insert(0, "/root/max/tools/frag"); import fetch
R = "/root/"; REPO = os.environ["VOTES_REPO"]; STEP = 3; t00 = time.time(); lock = threading.Lock()
def log(*a):
    with lock: s = "%7.0f " % (time.time() - t00) + " ".join(map(str, a)); print(s, flush=True); open(R + "run.log", "a").write(s + "\n")
ENV = dict(os.environ, NWC_MCC=R + "mcc/mcc", NWC_CACHE=R + "cache", NWC_TUNE="0", NWC_SEARCH="0", NWC_PREC_SET=R + "max/data/wsm-dec8.set")
def sh(cmd, env=ENV):
    r = subprocess.run(list(map(str, cmd)), env=env, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(" ".join(map(str, cmd)) + ": " + (r.stdout + r.stderr)[-600:])
    return r.stdout
def guard(f):
    def g(*a):
        try: f(*a)
        except BaseException as e: log("FAILED", f.__name__, repr(e)[:700]); os._exit(1)
    return g
class Scan:
    def __init__(s, n): s.n = n; s.have = set(); s.cv = threading.Condition()
    def head(s):
        fetch.main(R + "ct", [f"{s.n}:4", f"{s.n}:0:0,0,0,1,1,1"], 16); s.N = {l: json.load(open(f"{R}ct/{s.n}/{l}/zarr.json"))["shape"] for l in (0,)}
        os.makedirs(R + "out/" + s.n, exist_ok=True); m = f"{R}out/{s.n}/papyrus.mask"; log(sh([sys.executable, R + "max/tools/frag/mask.py", R + "uw", f"{R}ct/{s.n}/4", m]).strip()); s.mask = m
    def planes(s):   # the server gives a connection .6 MB/s: shards in ranges of 4 MB, 48 at once, the next planes begun early
        import urllib.request, urllib.error; u = f"{fetch.B}{s.n}/volumes/{fetch.V[s.n]}-8.139um-1.65m-99keV-masked.zarr/0/c/"; d = f"{R}ct/{s.n}/0/"; K = -(-s.N[0][0] // 1024); ny, nx = (-(-v // 1024) for v in s.N[0][1:])
        def req(q, h={}, m="GET"):
            for i in range(9):
                try:
                    with urllib.request.urlopen(urllib.request.Request(u + q, headers={"User-Agent": "zarr-fetch", **h}, method=m), timeout=60) as r:
                        n = int(r.headers["Content-Length"]); b = r.read() if m == "GET" else n
                        if m == "GET" and len(b) != n: raise OSError("short")
                        return b
                except urllib.error.HTTPError as e:
                    if e.code == 404: return None
                except OSError: pass
                time.sleep(2 ** min(i, 5))
            raise RuntimeError("cannot fetch " + q)
        def part(f, q, o, e):
            b = req(q, {"Range": f"bytes={o}-{e}"}); assert len(b) == e - o + 1; h = os.open(f, os.O_WRONLY); os.pwrite(h, b, o); os.close(h)
        with F.ThreadPoolExecutor(48) as p, F.ThreadPoolExecutor(3) as pl:
            def plane(k):
                t = time.time(); Q = [q for q in (f"{k}/{y}/{x}" for y in range(ny) for x in range(nx)) if not os.path.exists(d + "c/" + q)]; J = []; done = []; tot = 0
                for q, n in zip(Q, p.map(lambda q: req(q, m="HEAD"), Q)):
                    if n is None: continue
                    f = d + "c/" + q; os.makedirs(os.path.dirname(f), exist_ok=True); h = open(f + ".p", "wb"); h.truncate(n); h.close(); tot += n; done.append(f); J += [p.submit(part, f + ".p", q, o, min(o + (1 << 22), n) - 1) for o in range(0, n, 1 << 22)]
                for j in J: j.result()
                for f in done: os.replace(f + ".p", f)
                with s.cv: s.have.add((0, k)); s.cv.notify_all()
                log(s.n, f"plane {k}: {tot / 1e6:.0f} MB in {time.time() - t:.0f} s")
            list(pl.map(plane, range(K)))
    def need(s, l, a, b):
        w = {(l, k) for k in range(max(a, 0) // 1024, (min(b, s.N[l][0]) - 1) // 1024 + 1)}
        with s.cv:
            while not w <= s.have: s.cv.wait()
def main():
    from huggingface_hub import HfApi
    api = HfApi(token=open(R + ".hft").read().strip()); api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True); assert api.repo_info(REPO, repo_type="dataset").private, "the repo is not private"
    there = set(api.list_repo_files(REPO, repo_type="dataset")); log("there already:", len(there)); up = queue.Queue(); pq = queue.Queue(3); S = [Scan(n) for n in sys.argv[1:]]; ready = [threading.Event() for _ in S]
    def uploader():
        while (j := up.get()) is not None:
            d, k, pat, mark = j; t = time.time()
            for i in range(10):
                try: api.upload_folder(folder_path=d, path_in_repo=k, repo_id=REPO, repo_type="dataset", allow_patterns=pat, commit_message=mark); break
                except Exception as e: log("upload again", mark, type(e).__name__, str(e)[:200]); time.sleep(20 * (i + 1))
            else: raise RuntimeError("upload " + mark)
            log(f"up {mark}: {time.time() - t:.0f} s; {up.qsize()} waiting")
    def getter():
        for s, e in zip(S, ready): s.head(); e.set(); s.planes()
    def packer():
        while (j := pq.get()) is not None:
            s, l, a, b = j; o = f"{R}out/{s.n}/wsm{l}"; r = sh([R + "uw", "keep", f"{R}t/{s.n}{l}", o, a, b, "--drop", "1"]); log(s.n, l, r.strip())
            z = a // STEP; up.put((o, f"{s.n}/wsm{l}", ["zarr.json", "*/zarr.json", f"*/c/{z}/*", f"tiles/z{a:03d}-*"], f"{s.n} wsm{l} rows {a}-{b}"))
    def gpu():
        for l in (0, 78):
            for s, e in zip(S, ready):
                e.wait(); n = s.N[0][0]; rows = len([0, *range(l or 154, n - 192, 154), n - 192])
                if not l: up.put((R + "out/" + s.n, s.n, ["papyrus.mask"], s.n + " mask"))
                for a in range(0, rows, STEP):
                    b = min(a + STEP, rows)
                    if f"{s.n}/wsm{l}/tiles/z{a:03d}-{b:03d}.tsv" in there: continue
                    s.need(0, 154 * (a - 1), 154 * b + 193); t = time.time()
                    o = sh([R + "wsm", "tiles", R + "data/enc.pt", f"{R}ct/{s.n}/0", *s.N[0], f"{R}t/{s.n}{l}", "--overlap", "38", "--zt", f"{a},{b}", "--where", s.mask, "--shift", f"{l},{l},{l}"])
                    log(s.n, l, f"rows {a}-{b}: {time.time() - t:.0f} s |", [x for x in o.splitlines() if x.startswith("wsm tiles:")][-1][11:]); pq.put((s, l, a, b))
        pq.put(None)
    def norms():
        e = dict(ENV, UW_THREADS=str(max(4, os.cpu_count() * 5 // 8)))
        for s, r in zip(S, ready):
            r.wait(); os.makedirs(f"{R}out/{s.n}/ctdir", exist_ok=True)
            for z in range(0, s.N[0][0], 256):
                zb = min(z + 256, (s.N[0][0] - 1) // 8 * 8 + 8); f = f"z{z:05d}-{zb:05d}.uwn.zst"
                if f"{s.n}/ctdir/{f}" in there or os.path.exists(f"{R}out/{s.n}/ctdir/{f}"): continue
                s.need(0, z - 17, zb + 17); t = time.time(); o = f"{R}out/{s.n}/ctdir/{f}"; sh(["nice", "-n", "10", R + "uw", "norms", f"{R}ct/{s.n}/0", o[:-4] + ".p.zst", z, zb], e); os.replace(o[:-4] + ".p.zst", o); log(s.n, "ctdir", f, f"{time.time() - t:.0f} s, {os.path.getsize(f'{R}out/{s.n}/ctdir/{f}') / 1e6:.0f} MB")
            up.put((f"{R}out/{s.n}/ctdir", s.n + "/ctdir", ["z?????-?????.uwn.zst"], s.n + " ctdir"))
    os.makedirs(R + "t", exist_ok=True); ts = [threading.Thread(target=guard(f)) for f in (getter, gpu, norms, packer)]; us = [threading.Thread(target=guard(uploader))]
    for t in ts + us: t.start()
    for t in ts: t.join()
    for _ in us: up.put(None)
    for t in us: t.join()
    log("DONE", len(api.list_repo_files(REPO, repo_type="dataset")))
main()
