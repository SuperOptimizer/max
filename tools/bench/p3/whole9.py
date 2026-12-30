"""whole9.py K...: Paris 3's four grids slab by slab outward from the hard slab, each voted and packed as it is closed (docs/wsm.md, "The whole scroll as pieces"). On the rented machine, in /root.
slabs.txt: k z0 y0 ny x0 nx: slab k begins at z 11944 + 616 k (four steps of 154), its section box a whole number of steps from slab 0's, so all slabs share one lattice. Tiles of slab k: layers z0 + shift + 154 j, j 0..3, of four grids, in w/T/K/P/L*; each L* a job of one `wsm serve`, its place in org.txt; T/0/P/old: slab 0's first tiles.
Vote of slab k: z0 .. z0 + 744, 128 over the next, from its own tiles and the layers of both neighbours that reach in; uw vote --keep 2 --lam .1, packed (compact.py) into home/. A slab's tiles go when its packed files were unpacked and compared here (home/K.here) and its neighbours have what they need; the way home runs behind (home/K.ok, written by the other side after the hashes agree; only then do the packed files go here).
In memory: /dev/shm/ and the working folder's own name (SHM=another), so that two scrolls can be read on one machine; until 2026-12-27 both would have used /dev/shm itself, and one took the other's boxes away.
The card is to have tiles always: the next slab's box is cut into memory while this one is tiled (if memory allows; else the third of it that its first tiles read, and the rest beside those), votes run beside, and at the end of each slab the log says how long the card had no job and what it waited for.
The scan: the organisers' lossless packed copy (vc-delta3d), each file fetched once, the most urgent rows of chunks first (scanget.py). A list of slabs, the upper ones first, e.g. 1 2 .. 8 -1 -2 ..; a rerun goes on. w/STOP ends it after the run at hand.
whole9.py plan: the order of plan() instead (-13 to -10 before -9 to -5, then down to -19, then what was left out): border layers whose neighbour comes much later wait packed in this process' memory; were it lost, they are made again"""
import collections, os, sys, time, glob, shutil, subprocess, threading, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from scanget import Scan
W, SH = "w/", [(0, 0, 0), (18, 56, 96), (38, 114, 38), (56, 18, 134)]; T = {int(l.split()[0]): list(map(int, l.split()[1:])) for l in open("slabs.txt")}; SHM = os.environ.get("SHM", "/dev/shm/" + os.path.basename(os.getcwd())); CT = lambda k: f"{SHM}/ct{k}.u8"; HC = 710; HV = 744; Q = 512
U = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/2/"; Z = "w/z2/"; L = threading.Lock(); cl = collections.defaultdict(threading.Lock); WS = [None]; I = {"k": None, "t": 0, "end": 0, "idle": 0, "scan": 0, "disk": 0}
def log(*a):
    with L: open("logs/whole9.log", "a").write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")
def die(m): log("DEAD", m); os._exit(1)
def some(c, n=5, **k):   # again after a minute if it fails: the machine's memory is shared with the solves beside it
    for i in range(n):
        r = subprocess.run(c, **{"capture_output": True, "text": True, **k})
        if not r.returncode or i == n - 1 or i and r.returncode == -9: return r   # killed for memory twice (-9): it will be a third time; the run ends and another machine can take the piece
        log(f"again in a minute: {c[:4]} rc {r.returncode} {(r.stdout + r.stderr)[-200:]!r}"); time.sleep(60)
def sh(c, **k):
    r = some(c, **k)
    if r.returncode: die(f"{c[:6]} rc {r.returncode} {(r.stdout + r.stderr)[-400:]}")
    return r.stdout
def shard(k):
    pass   # before anything of file k of the scan is asked for
SC = Scan(U, Z, Q, int(os.environ.get("FETCH", 48)), lambda k: shard(k), die)
def span(l): return 154 * l, 154 * l + 192 + max(q[0] for q in SH)   # the planes of a slab's box that layer l reads in the four grids
def files(k): z, y, ny, x, nx = T[k]; return [(i, j, l) for i in range(z // Q, min(z + HC - 1, 17104) // Q + 1) for j in range(y // Q, min(y + ny - 1, 10600) // Q + 1) for l in range(x // Q, min(x + nx - 1, 10600) // Q + 1)]
def fetch(k, a=0, b=HC, p=0, go=lambda: True):   # planes a .. b - 1 of slab k's box of the scan are here (scanget.py); p: 0 the card waits for them, 1 the slab at hand, 2 the next, 3 .. the ones after it
    SC.begin(); c = SC.row; t, g = time.time(), SC.got
    z = T[k][0]; ok = SC.need([(q, r) for q in files(k) for r in [[r for r in range(Q // c) if z + a < q[0] * Q + (r + 1) * c and q[0] * Q + r * c < z + b]] if r], p, go); SC.got > g and log(f"slab {k}: planes {a}-{b - 1} of the scan {'here' if ok else 'left for later'} after {time.time() - t:.0f} s, {(SC.got - g) / 1e9:.1f} GB came meanwhile, {SC.got / 1e9:.1f} GB in this run"); return ok
def spare(K, one=False):   # the scan's files that no slab of K still reads go: a slab whose box is whole reads none; one: nor does a slab of which only the layer at hand is read, once that is in its .part
    K = [n for n in K if n is not None and not os.path.exists(CT(n)) and not (one and n in GOT and ONLY.get(n) is not None)]
    for j in {int(g.split("/")[-1]) for g in glob.glob(Z + "c/*")}: any(T[n][0] < (j + 1) * Q and j * Q < T[n][0] + HC for n in K) or SC.drop(j)
GOT = {}; FL = {}; ONLY = {}; CUT = set()   # slab: the planes of its box that lie in CT(k).part; the layer its first job reads; the one layer read of it for now; the slabs whose boxes are being made whole
def planes(k, a, b): z, y, ny, x, nx = T[k]; a < b and sh(["bin/vcbox", SC.now, *map(str, (z, y, x, HC, ny, nx)), CT(k) + ".part", "48", str(a), str(b)], env={**os.environ, "NT_VC_DEBLOCK": "0"})
def inrows(k, a, b): z, c = T[k][0], SC.row; return max(0, (z + a) // c * c - z), min(HC, -(-(z + b) // c) * c - z)   # planes a .. b - 1 and the others in the same rows of chunks: these are unpacked once
def grow(k, a, b, p): fetch(k, a, b, p); planes(k, a, b)
def ct1(k, l):   # of slab k's box what layer l reads in the four grids: a third of it, so that the card need not wait for the rest
    if k in GOT: return   # (the rest may be under way, and holds the lock)
    with cl[k]:
        if os.path.exists(CT(k)) or k in GOT: return
        t = time.time(); SC.begin(); a, b = inrows(k, *span(l)); os.path.exists(CT(k) + ".part") and os.remove(CT(k) + ".part"); grow(k, a, b, 0); GOT[k] = (a, b); log(f"slab {k}: scan of layer {l} ready, {time.time() - t:.0f} s")
def box(k, l):   # the file from which layer l of slab k can be read now; the rest of the box is cut beside its tiles, a layer after the other. A .part goes only when the next job is given out (tiles), so no job loses its file
    a, b = span(l); u = 0; os.path.exists(CT(k)) or ct1(k, l)
    while not os.path.exists(CT(k)):
        g = GOT.get(k, (HC, 0)); ok = g[0] <= a and b <= g[1]
        if not (ok and ONLY.get(k) is not None) and not any(t.name == CT(k) for t in threading.enumerate()): threading.Thread(target=beside, args=(ct, k), name=CT(k), daemon=True).start()
        if ok: return CT(k) + ".part"
        u or fetch(k, a, b); u = 1; time.sleep(.2)   # (now the most urgent rows; ct unpacks them)
    return CT(k)
def beside(f, k):
    try: f(k)
    except BaseException as e: die(f"slab {k}: {f.__name__}: {e!r}")
def ct(k):   # slab k's box of the scan in memory, whole once it has its name
    os.path.exists(CT(k)) or ct1(k, FL.get(k, 0))
    if os.path.exists(CT(k)): return
    with cl[k]:
        if os.path.exists(CT(k)): return
        CUT.add(k); t = time.time(); z, y, ny, x, nx = T[k]; P = CT(k) + ".part"; a, b = GOT[k]
        for l in range(4):
            e = inrows(k, *span(l))[1]
            if e > b: grow(k, b, e, 1); b = e; GOT[k] = (a, b)
        for l in (2, 1, 0):
            e = inrows(k, *span(l))[0]
            if e < a: grow(k, e, a, 1); a = e; GOT[k] = (a, b)
        u = time.time(); c = np.memmap(P, "u1", "r", shape=(HC, ny, nx))
        pr = subprocess.Popen(["zstd", "-q", "-f", "-9", "-T8", "-o", f"home/{k}.pap.zst"], stdin=subprocess.PIPE)   # the papyrus of its own 616 voxels, a bit a cell
        def pl(i): return np.packbits(c[2 * i:2 * i + 2].reshape(2, ny // 2, 2, nx // 2, 2).sum((0, 2, 4), dtype="u2") >= 680, axis=1).tobytes()
        with ThreadPoolExecutor(12) as e:
            for i in range(0, 308, 24): [pr.stdin.write(b) for b in e.map(pl, range(i, min(i + 24, 308)))]
        pr.stdin.close(); pr.wait() and die("pap"); os.link(P, CT(k)); GOT.pop(k, None); CUT.discard(k); log(f"slab {k}: scan ready, {u - t:.0f} s + papyrus {time.time() - u:.0f} s")
def mem():   # the memory that is free here: the host's, and on a rented share of it no more than the share's limit leaves (the page cache goes when it must)
    v = 1024 * int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]); g = "/sys/fs/cgroup/memory."
    try: m = open(g + "max").read().strip(); u = dict(l.split() for l in open(g + "stat")); return min(v, int(m) - int(u["anon"]) - int(u["shmem"])) if m.isdigit() else v
    except (OSError, KeyError, ValueError): return v
def fits(n):   # n bytes of a box beside a vote's files (12 GB) and its work: in memory, or with SHM on a disk there
    return mem() > 24e9 + (n if os.stat(SHM).st_dev == os.stat("/dev/shm").st_dev else 0) and shutil.disk_usage(SHM).free > n + 24e9
def room(g):
    w = 0
    while shutil.disk_usage("/root").free < g * 1e9:
        if not w: log("waits for", g, "GB"); WANT and spare(WANT)   # what was fetched for later slabs makes room first
        w in (1, 6, 30) and WANT and spare(WANT, True)
        w += 1; time.sleep(10); w > 720 and die("no room for two hours")
def have(k, p, a, b): return any(int(q.split("/")[-2][1]) <= a and b <= int(q.split("/")[-2][2]) for q in glob.glob(f"{W}T/{k}/{p}/L*/org.txt"))
def tiles(k, p, a, b, again=3):   # layers a .. b - 1 of grid p
    d = f"{W}T/{k}/{p}/L{a}{b}"; s = SH[p]; z, y, ny, x, nx = T[k]
    if have(k, p, a, b): return
    if b - a > 1: [tiles(k, p, i, i + 1) for i in range(a, b)]; return   # a layer at a time: no slower, and wants less free disk
    if I["k"] != k: idle(); I.update(k=k, t=I["end"] or time.time(), idle=0, scan=0, disk=0)
    e = I["end"] or time.time(); t = time.time(); C = box(k, a); u = time.time(); I["scan"] += u - t; ct_k(k, C)
    for f in glob.glob(CT("*")): f not in [CT(j) for j in (k, *WANT)] and os.remove(f)
    for f in glob.glob(CT("*") + ".part"):
        n = int(os.path.basename(f)[2:-8])
        if f != C and (os.path.exists(f[:-5]) or n not in (k, *WANT, *CUT)): os.path.exists(f[:-5]) or GOT.pop(n, None); os.remove(f)
    room(4 * (b - a) + 14); t = time.time(); I["disk"] += t - u; os.makedirs(d, exist_ok=True)   # (only when the boxes no slab wants any more are gone: on a small disk it would wait for what nobody else takes away)
    I["idle"] += time.time() - e; l = wsm([f"{C}@{(s[0] + 154 * a) * ny * nx}", str(154 * (b - a - 1) + 192), str(ny), str(nx), d, "--overlap", "38", "--shift", f"0,{s[1]},{s[2]}"] + ["--pack", "1"]); I["end"] = time.time()
    if not l and again: log(f"again in a minute: tiles {k} {p} {a}: wsm ended, see logs/wsm.log"); time.sleep(60); return tiles(k, p, a, b, again - 1)
    if not l: die(f"tiles {k} {p} {a}: wsm ended, see logs/wsm.log")
    open(d + "/org.txt", "w").write(f"{z + s[0] + 154 * a} {y} {x}"); log(f"slab {k} grid {p} layers {a}-{b - 1}: {I['end'] - t:.0f} s; {l[11:]}")
    if os.path.exists("w/STOP"): die("STOP")
def ct_k(k, C):   # w/ct.k says: slab k's box is whole (gritwatch.py reads it). Its files of the scan in w/z2 may be gone by then (spare)
    if C == CT(k): open("w/ct.k", "w").write(str(k))
def wsm(a):   # a job for the one long-lived wsm (it loads and compiles once, and holds the card's memory all along); its closing line, or nothing if it ended
    if not WS[0] or WS[0].poll() is not None: WS[0] = subprocess.Popen(["bin/wsm", "serve", "w.pt.zst"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("logs/wsm.log", "a"), text=True)
    try:
        WS[0].stdin.write(" ".join(a) + "\n"); WS[0].stdin.flush()
        for l in WS[0].stdout:
            if l.startswith("wsm tiles:"): return l.strip()
    except BrokenPipeError: pass
    WS[0].wait(); return ""
def idle():
    if I["k"] is not None: log(f"slab {I['k']}: the card had no tiles for {I['idle']:.0f} of {I['end'] - I['t']:.0f} s (scan {I['scan']:.0f}, disk {I['disk']:.0f})")
def rows(g): return [w for v in glob.glob(g + "/tiles*.tsv") for w in (l.split() for l in open(v)) if w and w[0].isdigit()]
def vote(k):
    if os.path.exists(f"home/{k}.sums.txt"): return
    t = time.time(); z, y, ny, x, nx = T[k]; V = f"{W}V/{k}"; M = SHM + "/v"; shutil.rmtree(M, True); os.makedirs(M);   # the vote's own files (12 GB) in memory: on the disk they filled it
    o = np.array([z, y, x]); n = np.array([HV, ny, nx]); ar = []; tot = []
    for p in range(4):
        d = f"{V}/p{p}"; os.makedirs(d, exist_ok=True); seen = set(); c = 0; ls = []
        with open(d + "/tiles.tsv", "w") as f:
            for g in [q for j in (k, k - 1, k + 1) for q in sorted(glob.glob(f"{W}T/{j}/{p}/*")) if os.path.exists(q + "/org.txt")]:
                O = np.array(list(map(int, open(g + "/org.txt").read().split())))
                for w in rows(g):
                    if g.endswith("old") and (int(w[4]) == 448 or (k and p and int(w[4]) == 0)): continue   # slab 0's first tiles: those set at the box's ends are no layer of the lattice
                    at = O + np.array(list(map(int, w[4:7]))) - o; u = f"{g}/t{int(w[0]):07d}.bin"
                    if not (((at > 8 - 192) & (at < n - 8)).all() and tuple(at) not in seen and os.path.exists(u)): continue
                    seen.add(tuple(at)); ls.append((tuple(int(v) for v in np.rint((at + o - np.array([11944, 2688, 704]) - SH[p]) / 154).astype(int) + 200), tuple(at), u))
            for g, at, u in sorted(ls): h = f"{d}/t{c:07d}.bin"; os.path.exists(h) and os.remove(h); os.link(u, h); f.write("\t".join([str(c), *map(str, g), *map(str, np.array(at) + 192)]) + "\n"); c += 1   # uw vote pairs neighbours by these places on the lattice, and wants them in order
        ar.append(f"{d},192,1,-192,-192,-192"); tot.append(c)
    if min(tot) < int(os.environ.get("MINTILES", 100)): die(f"slab {k}: tiles {tot}")
    log(f"slab {k}: vote of {tot} tiles"); r = some(["nice", "bin/uwk", "vote", f"{M}/{k}", str(HV), str(ny), str(nx), *ar, "--org", f"{z},{y},{x}", "--umb", "umb0.txt", "--sense", "-1", "--vote", "0", "--lam", ".1", "--sect", "128,32,8", "--keep", "2"], capture_output=True, text=True); open(f"logs/vote{k}.log", "w").write(r.stdout + r.stderr)
    if r.returncode: die(f"vote {k} rc {r.returncode} {r.stderr[-300:]}")
    m = time.time(); sh(["python3", "max/tools/bench/p3/compact.py", "pack", f"{M}/{k}", str(HV), str(ny), str(nx), "home"]); sh(["python3", "max/tools/bench/p3/compact.py", "check", f"{M}/{k}", str(HV), str(ny), str(nx), "home"]); open(f"home/{k}.here", "w").close(); log(f"slab {k}: voted {m - t:.0f} s, packed {time.time() - m:.0f} s, {sum(os.path.getsize(f) for f in glob.glob(f'home/{k}.*')) / 1e9:.2f} GB; {[q.strip() for q in r.stdout.splitlines() if 'not solved' in q or 'left out' in q]}"); shutil.rmtree(V); shutil.rmtree(M)
def drop(k, keep):   # tiles of slab k but the layers in keep, once its packed files were unpacked and compared here (home/K.here; the way home runs behind)
    while not os.path.exists(f"home/{k}.here"): time.sleep(5)
    n = 0
    for g in glob.glob(f"{W}T/{k}/*/*"):
        if not os.path.exists(g + "/org.txt"): continue
        a, s = int(open(g + "/org.txt").read().split()[0]) - T[k][0], SH[int(g.split("/")[-2])][0]
        for w in rows(g):
            u = f"{g}/t{int(w[0]):07d}.bin"
            if (a + int(w[4]) - s) / 154 not in keep and os.path.exists(u): os.remove(u); n += 1
    log(f"slab {k}: {n} tiles dropped, layers {sorted(keep)} kept")
def late(k): time.sleep(400); room(95); fetch(k, p=2)
HOLD = {}; WANT = []; LATER = []   # WANT: the slab at hand and the next; LATER: (slab, planes from, to) after them
def bins(k, l): return [f"{W}T/{k}/{p}/L{l}{l + 1}" for p in range(4)]
def hold(k, l):   # layer l of slab k into memory, its tiles off the disk
    t = time.time()
    for d in bins(k, l):
        f = sorted(q for q in os.listdir(d) if q.endswith(".bin"))
        if not f: continue   # lost in a stop: back() makes them again
        a = subprocess.Popen(["tar", "cf", "-", "-C", d, "-T", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE); z = subprocess.Popen(["nice", "zstd", "-q", "-1", "-T6"], stdin=a.stdout, stdout=subprocess.PIPE); threading.Thread(target=lambda: (a.stdin.write("\n".join(f).encode()), a.stdin.close()), daemon=True).start(); b = z.stdout.read()
        if a.wait() or z.wait() or subprocess.run(["zstd", "-q", "-t", "-"], input=b).returncode: die(f"hold {d}")
        HOLD[d] = b; [os.remove(f"{d}/{q}") for q in f]
    log(f"slab {k}: layer {l} kept in memory, {sum(len(HOLD.get(d, "")) for d in bins(k, l)) / 1e9:.1f} GB, {time.time() - t:.0f} s")
def back(k, l):
    for d in bins(k, l):
        if d in HOLD: room(8); z = subprocess.Popen(["zstd", "-q", "-d"], stdin=subprocess.PIPE, stdout=subprocess.PIPE); x = subprocess.Popen(["tar", "xf", "-", "-C", d], stdin=z.stdout); z.stdin.write(HOLD.pop(d)); z.stdin.close(); (z.wait() or x.wait()) and die(f"back {d}")
        elif not any(q.endswith(".bin") for q in os.listdir(d)): os.remove(d + "/org.txt")   # lost: tiles() makes it again
    [tiles(k, p, l, l + 1) for p in range(4)]
def plan():
    P = [("t", -4, 0, 4), ("t", -5, 3, 4), ("v", -4, [("d", -4, {0}), ("d", -3, set()), ("h", -4, 0), ("h", -5, 3)]), ("t", -9, 0, 1), ("t", -10, 0, 4), ("t", -11, 3, 4), ("v", -10, [("d", -10, {0, 3}), ("h", -9, 0), ("h", -10, 3)])]
    for k in range(-11, -20, -1): P += [("t", k, 0, 3)] + ([("t", k - 1, 3, 4)] if k > -19 else []) + [("v", k, [("d", k, {0} if k > -19 else set())] + [("d", k + 1, set())])]
    P += [("r", -4, 0), ("r", -5, 3)]
    for k in (-5, -6, -7): P += [("t", k, 0, 3), ("t", k - 1, 3, 4), ("v", k, [("d", k, {0}), ("d", k + 1, set())])]
    return P + [("t", -8, 0, 3), ("t", -9, 3, 4), ("v", -8, [("d", -8, {0}), ("d", -7, set())]), ("r", -9, 0), ("t", -9, 1, 3), ("r", -10, 3), ("v", -9, [("d", -9, set()), ("d", -8, set()), ("d", -10, set())])]
def ahead(k):   # the next slab's scan while this one is tiled, and its box if there is memory for it beside a vote's files (12 GB); then the scan of the slabs after it, as long as a slab's tiles still have room on the disk
    t = time.time(); later = list(LATER)
    while k in WANT and shutil.disk_usage("/root").free < 95e9: time.sleep(10)
    if k in WANT and not os.path.exists(CT(k)): fetch(k, *span(FL[k]), p=2); ONLY.get(k) is None and fetch(k, p=2); ONLY.get(WANT[0]) is None and time.sleep(max(0, t + 120 - time.time()))   # (by then this slab's own box has its memory)
    if k in WANT: g = HC * T[k][2] * T[k][4]; fits(.35 * g) and ct1(k, FL[k]) if k in WANT else None; fits((.65 if k in GOT else 1) * g) and ct(k) if k in WANT and ONLY.get(k) is None else None; k in WANT and ONLY.get(k) is None and not os.path.exists(CT(k)) and log(f"slab {k}: no memory for its whole box ahead, {min(mem(), shutil.disk_usage(SHM).free) / 1e9:.0f} GB free, {g / 1e9:.0f} wanted beside 24")
    far = lambda: WANT[1] == k and not shutil.disk_usage("/root").free < 95e9 + 6e10
    for i, (j, a, b) in enumerate(later):
        while not (far() and fetch(j, a, b, 3 + i, far)):
            if WANT[1] != k: return
            time.sleep(10)
def lacks(P):   # with the packed votes of finished slabs back in home/ on a new machine: only those layers are tiled which an unfinished slab reads: its own, the lowest of the slab above, the highest of the slab below
    if any(s[0] == "r" for s in P): return P   # Paris 3's order, with layers held in memory: as it is
    todo = [s[1] for s in P if s[0] == "v" and not os.path.exists(f"home/{s[1]}.sums.txt")]; use = {q for k in todo for q in [(k, l) for l in range(4)] + [(k + 1, 0), (k - 1, 3)]}; O = []
    for s in P:
        if s[0] != "t": O.append(s); continue
        for l in range(s[2], s[3]):
            if (s[1], l) in use: O[-1:] = [("t", s[1], O[-1][2], l + 1)] if O and O[-1][0] == "t" and O[-1][1] == s[1] and O[-1][3] == l else O[-1:] + [("t", s[1], l, l + 1)]
    return O
def run(P):
    E = ThreadPoolExecutor(1); J = []
    def closed(k, acts):
        try: vote(k); [{"d": drop, "h": hold}[a](*q) for a, *q in acts]
        except BaseException as e: die(f"slab {k}: {e!r}")
    done = lambda q: q[0] == "t" and all(have(q[1], p, i, i + 1) for p in range(4) for i in range(q[2], q[3])) or q[0] == "v" and os.path.exists(f"home/{q[1]}.sums.txt") and all(d[0] == "d" for d in q[2])
    def visit(i):   # the slab whose tiles begin with step i: the one layer that is read of it now, if it comes again later or is not voted here: its box need not be whole then
        k = P[i][1]; n = next((j for j in range(i, len(P)) if P[j][:2] != ("t", k)), len(P)); l = [v for s in P[i:n] for v in range(s[2], s[3])]; again = any(s[:2] == ("t", k) and not done(s) for s in P[n:]); FL[k] = next(j for s in P[i:n] for p in range(4) for j in range(s[2], s[3]) if not have(k, p, j, j + 1)); ONLY[k] = l[0] if len(l) == 1 and (again or ("v", k) not in [s[:2] for s in P[n:]]) else None; return n
    for i, (a, k, *q) in enumerate(P):
        if done(P[i]): continue
        if a == "t":
            x = next((j for j in range(i + 1, len(P)) if P[j][0] == "t" and P[j][1] != k and not done(P[j])), None); nx = None if x is None else P[x][1]
            if WANT != [k, nx]:
                visit(i); later = {}
                for s in P[visit(x):] if nx is not None else ():
                    if s[0] == "t" and not done(s): (a, b), (c, d) = (span(s[2])[0], span(s[3] - 1)[1]), later.get(s[1], (HC, 0)); later[s[1]] = min(a, c), max(b, d)
                WANT[:] = [k, nx]; LATER[:] = [(j, *v) for j, v in later.items()]; spare(WANT if shutil.disk_usage("/root").free < 95e9 else [*WANT, *later])
                nx is None or threading.Thread(target=beside, args=(ahead, nx), daemon=True).start()
            [tiles(k, p, q[0], q[1]) for p in range(4)]
        elif a == "v": J.append(E.submit(closed, k, q[0]))
        else: [j.result() for j in J]; back(k, q[0])
    [j.result() for j in J]; idle(); log("ALL DONE")
if __name__ == "__main__":
    os.makedirs(SHM, exist_ok=True); os.makedirs("home", exist_ok=True); os.makedirs(W + "V", exist_ok=True)
    if sys.argv[1] == "plan": run(lacks(plan())); sys.exit()
    O = [int(v) for v in sys.argv[1:]]; E = ThreadPoolExecutor(1); J = []
    def closed(k, keep):
        try: vote(k); drop(k, keep); k and drop(k - (1 if k > 0 else -1), set())   # the neighbour's border layer has served
        except BaseException as e: die(f"slab {k}: {e!r}")
    os.path.exists('home/0.sums.txt') or [tiles(0, p, 3, 4) for p in range(4)]
    for D, ks in ((1, [k for k in O if k > 0]), (-1, [k for k in O if k < 0])):
        for i, k in enumerate(ks):
            nx = ks[i + 1] if i + 1 < len(ks) else None; first, rest = ((0, 1), (1, 4)) if D > 0 else ((3, 4), (0, 3)); D < 0 and i == 0 and [tiles(0, p, 0, 1) for p in range(4)]; all(have(k, p, a, a + 1) for p in range(4) for a in range(4)) or ct(k)   # (slab 0's lowest layer again: kept through the upper half it would fill the disk)
            if nx is not None:   # planes of the scan that no later slab on this side reads
                for q in glob.glob(Z + "c/*"): j = int(q.split("/")[-1]); ((j + 1) * Q <= T[nx][0] if D > 0 else j * Q >= T[nx][0] + HC) and SC.drop(j)
                threading.Thread(target=late, args=(nx,), daemon=True).start()
            [tiles(k, p, *first) for p in range(4)]; pr = k - D
            if pr or D > 0: J.append(E.submit(closed, pr, {3} if D > 0 else {0}))
            [tiles(k, p, *rest) for p in range(4)]
            if nx is None: J.append(E.submit(closed, k, set())); os.path.exists(Z + "c") and shutil.rmtree(Z + "c")
    [j.result() for j in J]; idle(); log("ALL DONE")
