"""run.py check | tiles A B | all: WSM v3 and the CT's sheet directions over PHercParis3's level 2, finished packs to the private HF repo; goes on where the repo stands"""
import os, sys, time, threading, queue, subprocess, itertools, urllib.request, urllib.error, concurrent.futures as F
R = "/root/"; Z = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/2"
S = R + "scan.zarr/2/"; N = (17105, 10601, 10601); REPO = os.environ["VOTES_REPO"]; T = "tiles/wsm3-dec8-192-38/"; C = "ctdir/"; ROWS = (N[0] - 192 + 153) // 154 + 1; STEP = 3
t00 = time.time(); have = set(); cv = threading.Condition(); lock = threading.Lock()
def log(*a):
    with lock: s = "%7.0f " % (time.time() - t00) + " ".join(map(str, a)); print(s, flush=True); open(R + "run.log", "a").write(s + "\n")
def get(u, o):
    if os.path.exists(o): return os.path.getsize(o)
    os.makedirs(os.path.dirname(o), exist_ok=True)
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8"}), timeout=60) as r, open(o + ".p", "wb") as f:
                n = int(r.headers["Content-Length"])
                while c := r.read(1 << 22): f.write(c)
            if os.path.getsize(o + ".p") != n: raise IOError("short")
            os.rename(o + ".p", o); return n
        except urllib.error.HTTPError as e:
            if e.code == 404: return 0
            time.sleep(3 * t + 1)
        except Exception: time.sleep(3 * t + 1)
    raise SystemExit("cannot fetch " + u)
def planes(ps, workers=16):
    get(Z + "/zarr.json", S + "zarr.json")
    with F.ThreadPoolExecutor(workers) as p:
        for k in ps:
            t = time.time(); n = sum(p.map(lambda q: get(Z + "/c/%d/%d/%d" % q, S + "c/%d/%d/%d" % q), itertools.product([k], range(11), range(11))))
            with cv: have.add(k); cv.notify_all()
            log("plane %d: %.1f GB in %.0f s" % (k, n / 1e9, time.time() - t))
def need(z0, z1):
    ps = set(range(max(z0, 0) // 1024, (min(z1, N[0]) - 1) // 1024 + 1))
    with cv:
        while not ps <= have: cv.wait()
ENV = dict(os.environ, NWC_MCC=R + "mcc/mcc", NWC_CACHE=R + "cache", NWC_TUNE="0", NWC_SEARCH="0", NWC_PREC_SET=R + "max/data/wsm-dec8.set")
def sh(cmd, env=ENV):
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(" ".join(cmd) + ": " + (r.stdout + r.stderr)[-600:])
    return r.stdout
def tiles(a, b, out="t", extra=()):
    need(154 * a, 154 * (b - 1) + 192); t = time.time()
    o = sh([R + "wsm", "tiles", R + "data/enc.pt", S, *map(str, N), R + out, "--overlap", "38", "--zt", f"{a},{b}", *extra]); l = [x for x in o.splitlines() if x.startswith("wsm tiles:")][-1]
    log(f"rows {a}-{b}: {time.time() - t:.0f} s |", l[11:]); return l
def pack(a, b):
    f = f"z{a:03d}-{b:03d}.wsp.zst"; sh([R + "uw", "pack", R + "t", R + "out/" + f, str(a), str(b), "--drop", "1"]); return f
def main():
    from huggingface_hub import HfApi
    api = HfApi(token=open(R + ".hft").read().strip()); api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    assert api.repo_info(REPO, repo_type="dataset").private, "the repo is not private"
    there = set(api.list_repo_files(REPO, repo_type="dataset")); os.makedirs(R + "out", exist_ok=True); up = queue.Queue(); fail = []; log("there already:", len(there))
    def guard(f):
        def g():
            try: f()
            except BaseException as e: fail.append(repr(e)); log("FAILED", f.__name__, repr(e)[:700]); os._exit(1)
        return g
    def uploader():
        while (j := up.get()) is not None:
            f, k = j; n = os.path.getsize(R + "out/" + f); t = time.time()
            for i in range(10):
                try: api.upload_file(path_or_fileobj=R + "out/" + f, path_in_repo=k + f, repo_id=REPO, repo_type="dataset", commit_message=k + f); break
                except Exception as e: log("upload again", f, type(e).__name__); time.sleep(20 * (i + 1))
            else: raise RuntimeError("upload " + f)
            os.remove(R + "out/" + f); log(f"up {k}{f}: {n / 1e9:.2f} GB, {time.time() - t:.0f} s; {up.qsize()} waiting")
    pq = queue.Queue(2)
    def packer():
        while (j := pq.get()) is not None: t = time.time(); f = pack(*j); log(f"packed {f}: {os.path.getsize(R + 'out/' + f) / 1e9:.2f} GB, {time.time() - t:.0f} s"); up.put((f, T))
    def gpu():
        mid = ROWS // 2 // STEP * STEP; todo = sorted(range(0, ROWS, STEP), key=lambda a: (a != mid, a))
        for a in todo:
            b = min(a + STEP, ROWS)
            if T + f"z{a:03d}-{b:03d}.wsp.zst" in there: continue
            tiles(a, b); pq.put((a, b))
        pq.put(None)
    def norms():
        e = dict(ENV, UW_THREADS=str(max(4, os.cpu_count() * 5 // 8)))
        for z in range(0, N[0] + 7, 256):
            zb = min(z + 256, (N[0] - 1) // 8 * 8 + 8); f = f"z{z:05d}-{zb:05d}.uwn.zst"
            if zb <= z or C + f in there: continue
            need(z - 17, zb + 17); t = time.time(); o = sh(["nice", "-n", "10", R + "uw", "norms", S, R + "out/" + f, str(z), str(zb)], e); log("ctdir", f, f"{time.time() - t:.0f} s, {os.path.getsize(R + 'out/' + f) / 1e6:.0f} MB |", o.strip()[-60:]); up.put((f, C))
    mp = ROWS // 2 // STEP * STEP * 154 // 1024; order = [mp] + [k for k in range(17) if k != mp]
    if 154 * (ROWS // 2 // STEP * STEP + STEP) + 38 > 1024 * (mp + 1): order = [mp, mp + 1] + [k for k in range(17) if k not in (mp, mp + 1)]
    ts = [threading.Thread(target=guard(f)) for f in (lambda: planes(order), gpu, norms, packer)]; us = [threading.Thread(target=guard(uploader)) for _ in range(3)]
    for t in ts + us: t.start()
    for t in ts: t.join()
    for _ in us: up.put(None)
    for t in us: t.join()
    now = set(api.list_repo_files(REPO, repo_type="dataset")); w = [T + f"z{a:03d}-{min(a + STEP, ROWS):03d}.wsp.zst" for a in range(0, ROWS, STEP)]; miss = [x for x in w if x not in now]
    log("DONE" if not miss else "MISSING", len(now), miss)
def check():
    """dec8 and bf16 against f32 on three crops of the scroll, by the committed rule"""
    planes(sorted({k for z in (3000, 8600, 14000) for k in range(z // 1024, (z + 499) // 1024 + 1)}))
    import json
    for i, (z, y, x) in enumerate(json.load(open(R + "crops.json"))):
        for p in ("f32", "bf16", "dec8"):
            e = {k: v for k, v in ENV.items() if k != "NWC_PREC_SET"}
            if p == "f32": e["NWC_PREC"] = "f32"
            if p == "dec8": e = ENV
            o = sh([R + "wsm", "tiles", R + "data/enc.pt", S, "500", "500", "500", R + f"c{i}-{p}", "--org", f"{z},{y},{x}"], e); log(i, p, o.strip().splitlines()[-1][:200])
        for a, b in (("f32", "dec8"), ("bf16", "dec8"), ("f32", "bf16")): log(f"crop {i} {a} : {b} |", sh(["python3", R + "max/tools/wsmtilecmp.py", R + f"c{i}-{a}", R + f"c{i}-{b}"]).strip())
    log("CHECKED")
if sys.argv[1] == "check": check()
elif sys.argv[1] == "all": main()
