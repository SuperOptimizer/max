"""windvol.py ROOT SCROLL [PART] [--uw PROGRAM] [--slide DIR] [--threads N] [--ram GB] [--parts 1..4] [--rate MB/s] [--day YYYYMMDD] [--anyway] [--note TEXT] [--until STEP] [--keep GB] [--given DIR [--given-scale F]]
A dense winding volume (a winding for every place of a scroll) from what lies on dl.ash2txt.org: the flat strip and the votes of its winding net. From nothing to a folder ready to be uploaded, on Linux or Windows:
  fetch   the strip's map and lists, the votes (dphi, pap); every hash checked        mask    where the scroll is, from the votes (votemask.py)
  slide   does the ink agree with the count of turns? (--slide: the folder with slide.py; without it: not tried). A slip in every ink map there is: it ends here, code 3; --anyway goes on and the README says so
  numbers uw line, strip, pair, quick, loop: one number for every node of the strip    dense   uw dense --along 1: the cells, slab by slab, begun again where it stood if it hangs
  walk    uw walk: how well do numbers hold along the sheets?      film    uw beyond with the scan at the cells' size: film round the scroll is no papyrus (not where vcget refuses the scan)
  cut     with --given, or --cut: the volume's surfaces, a tifxyz a turn (ROOT/SCROLL-PART/turns; not packed), and the report on the patches, turns/given.tsv
  pics    three planes coloured by wrap                             pack    ROOT/out/SCROLL/representations/predictions/windings/dense-9.6um-DAY[-RESERVED][-NOT-FOR-TRAINING]: layers, centre line, README, readwind.py, files.tsv
What each scroll needs stands in windvol.tsv beside this file. PART: whole, lower or reserved, if a scroll has two. ROOT/SCROLL-PART is the work folder; a step that has ended is not done again (ROOT/SCROLL-PART/times.tsv).
--ram: how much memory it may take (else what is free: in a rented container that may be the whole machine's, so say it there); the next slab's strip is laid beside a slab where two fit; a slab is cut in 2, 3 or 4 parts where it does not fit whole (--parts sets it). --keep: so much of the disk stays free (GB), or it does not begin. --given: patches known to be good, a tifxyz folder each, held as they are; DIR/given.txt says what number each has, if it is known (docs/unroll.md, "Patches known to be good"); --given-scale: their coordinates times F are voxels of the strip's level. It never uploads and never deletes: its last line is "READY folder size". Needs uw, Python with numpy, scipy, Pillow, zstandard, and curl; a card with 3 GB free makes one part of `uw dense` faster and is not needed."""
import argparse, collections, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); BASE = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; EXE = ".exe" if os.name == "nt" else ""
A = argparse.ArgumentParser(); A.add_argument("root"); A.add_argument("scroll"); A.add_argument("part", nargs="?"); A.add_argument("--uw", default=os.path.join(HERE, "..", "..", "out", "uw" + EXE)); A.add_argument("--slide"); A.add_argument("--threads", type=int, default=0)
A.add_argument("--ram", type=float, default=0); A.add_argument("--parts", type=int, default=0); A.add_argument("--rate", type=float, default=0); A.add_argument("--day", default=time.strftime("%Y%m%d", time.gmtime())); A.add_argument("--anyway", action="store_true"); A.add_argument("--note", default=""); A.add_argument("--until", default="pack"); A.add_argument("--keep", type=float, default=5); A.add_argument("--given"); A.add_argument("--given-scale", type=float, default=1); A.add_argument("--cut", action="store_true")
STEPS = ("fetch", "mask", "slide", "numbers", "dense", "walk", "film", "cut", "pics", "pack")
def table(p): L = [l.split("\t") for l in open(p, encoding="utf-8").read().split("\n") if l and l[0] != "#"]; return [dict(zip(L[0], r + [""] * 99)) for r in L[1:]]
def say(*a): print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()
def get(u, p, h=None, need=True):   # a file, once; with its hash, or as it comes
    if os.path.exists(p) and (h is None or sha(p) == h): return 0
    os.makedirs(os.path.dirname(p), exist_ok=True); r = 0
    for t in range(6):
        r = subprocess.run(["curl", "-s", "-f", "-L", "-m", "3000", *(["--limit-rate", f"{int(O.rate * 1e6 / 4)}"] if O.rate else []), "-o", p + ".part", u]).returncode
        if r == 22 and not need: return None
        if r == 0 and (h is None or sha(p + ".part") == h): os.replace(p + ".part", p); return os.path.getsize(p)
        time.sleep(5 * (t + 1))
    raise SystemExit(f"FAILED to fetch {u} ({r})")
def ram():   # GB this machine may use now
    try: g = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) / 1048576
    except OSError:
        import ctypes
        class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total", "avail", "tp", "ap", "tv", "av", "x")]
        m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.avail / 2 ** 30
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try: g = min(g, int(open(f).read()) / 2 ** 30)
        except (OSError, ValueError): pass
    return g
def run(name, *a, log=None, ok=(0,), keep="w"):
    t = time.time(); e = dict(os.environ, UW_THREADS=str(N), UW_TIME="1", UW_WATCH=os.environ.get("UW_WATCH", "1800")); f = open(log, keep) if log else subprocess.PIPE; r = subprocess.run([str(v) for v in a], env=e, stdout=f, stderr=subprocess.STDOUT, text=True)
    s = r.stdout if not log else open(log, errors="replace").read()[-3000:]; tail = [l for l in (s or "").split("\n") if l.strip()][-1:]
    if r.returncode not in ok: raise SystemExit(f"FAILED {name} with {r.returncode}: " + "\n".join((s or "").split("\n")[-12:]))
    say(f"  {name}: {time.time() - t:.0f} s; {(tail or [''])[0][:220]}"); return r.returncode
def slabs(): return [(l[0], [int(v) for v in l[1:4]], [int(v) for v in l[4:7]], l[7] if len(l) > 7 else "") for l in (x.split("\t") for x in open(W + "/votes/slabs.tsv").read().split("\n")[1:]) if len(l) > 6]
def fetch():
    s = f"{BASE}{SC}/segments/{T['strip']}"; os.makedirs(W + "/votes", exist_ok=True); n = 0; V = []; S = []; get(s + "/files.tsv", W + "/files.tsv"); get(s + "/README.txt", W + "/strip-README.txt", need=False); many = "+" in T["votes"]
    for i, name in enumerate(T["votes"].split("+")):   # two folders of votes (the part below the reserved third and the third) become one row of slabs
        v = f"{BASE}{SC}/representations/predictions/windings/{name}"; pre = "abc"[i] if many else ""; f = f"{W}/votes{i}"; get(v + "/slabs.tsv", f + "-slabs.tsv"); get(v + "/files.tsv", f + "-files.tsv"); L = [l for l in open(f + "-slabs.tsv", encoding="utf-8").read().split("\n") if l]; S += (L[:1] if not i else []) + [pre + l for l in L[1:]]
        V += [(f"{v}/{q[0]}", f"{W}/votes/{pre}{q[0]}", q[2]) for q in (l.split("\t") for l in open(f + "-files.tsv", encoding="utf-8").read().split("\n")[1:]) if len(q) > 2 and q[0].endswith(("/dphi.zst", "/pap.zst"))]
    open(W + "/votes/slabs.tsv", "w", newline="\n").write("\n".join(S) + "\n")
    H = {q[0]: q[2] for q in (l.split("\t") for l in open(W + "/files.tsv", encoding="utf-8").read().split("\n")[1:]) if len(q) > 2}; J = []
    for f in ("centre-line-z-y-x.txt", "strip.json", "never-train.tsv"):
        if f in H: get(f"{s}/{f}", f"{W}/{f}", H[f])
    M = sorted(f for f in H if f.startswith("map/unroll.map")); t = time.time()
    if not os.path.exists(W + "/unroll.map"): J += [(f"{s}/{f}", f"{W}/{f}", H[f]) for f in M]
    J += V; size = [(q[0], int(q[1])) for f in glob.glob(W + "/*files.tsv") for q in (l.split("\t") for l in open(f, encoding="utf-8").read().split("\n")[1:]) if len(q) > 2 and q[1].isdigit()]
    m = sum(k for f, k in size if f in M) / 1e9; b = sum(616 * a[2][1] * a[2][2] for a in slabs()) / 8e9; v = sum(k for f, k in size if f.endswith(("/dphi.zst", "/pap.zst"))) / 1e9; need = v + 6.8 * m + .7 * b; free = shutil.disk_usage(W).free / 1e9
    say(f"  {b:.0f} thousand million cells; {v + m:.0f} GB to fetch, {need:.0f} GB of the disk in all, {free:.0f} free")
    if free < need + O.keep and not os.path.exists(W + "/unroll.map"): raise SystemExit(f"NO ROOM: {need:.0f} GB needed and {O.keep:.0f} to stay free")
    with cf.ThreadPoolExecutor(4) as p:
        for b in p.map(lambda j: get(*j), J): n += b or 0
    if not os.path.exists(W + "/unroll.map"):
        with open(W + "/unroll.map.part", "wb") as o:
            for f in M:
                with open(f"{W}/{f}", "rb") as i: shutil.copyfileobj(i, o, 1 << 22)
        os.replace(W + "/unroll.map.part", W + "/unroll.map"); [os.remove(f"{W}/{f}") for f in M]
    say(f"  {n / 1e9:.1f} GB in {time.time() - t:.0f} s")
def level():   # the size of the strip's level, from the scan's own description
    return json.load(urllib.request.urlopen(urllib.request.Request(f"{BASE}{SC}/volumes/{T['scan']}/{T['level']}/zarr.json", headers={"User-Agent": "zarr-fetch"}), timeout=60))["shape"]
def mask():   # and the centre line, and which way the strip is wound (slabs.tsv says what the votes were made with, which may be the other way)
    import votemask
    os.makedirs(W + "/whole", exist_ok=True); run("line", U, "line", W + "/unroll.map", W + "/whole/line.txt", log=W + "/whole/line.log"); s = re.search(r"is wound ([+-]1)", open(W + "/whole/line.log").read())[1]; open(W + "/sense.txt", "w").write(str(int(s))); v = {a[3].strip() for a in slabs()} - {""}
    if v and v != {str(int(s))}: say(f"  the votes were made with the sense {', '.join(v)}, the strip is wound {s}: the strip's is taken")
    n = level(); json.dump(n, open(W + "/level.json", "w")); say(" ", votemask.mask(W + "/votes", n, W + "/mask32", min(N, 12)))
def slide():
    if not O.slide: say("  no --slide: whether the ink agrees with the count is not tried"); return
    ink = "ink2d-small-2.8m-" + T["strip"]; pic = f"segments/{T['strip']}/ink/reader-v3-v4-studio"; has = lambda u: subprocess.run(["curl", "-s", "-f", "-o", os.devnull, u]).returncode == 0
    if not has(f"{BASE}{SC}/representations/predictions/ink/{ink}/map.json"): say("  no ink map of the small net: not tried"); return
    e = dict(os.environ, NP=str(min(N, 12)), OMP_NUM_THREADS="1"); q = [sys.executable, os.path.join(O.slide, "slide.py"), SC, T["strip"], ink, W + "/slide"] + ([pic] if has(f"{BASE}{SC}/{pic}/ink-000.jpg") or has(f"{BASE}{SC}/{pic}/ink-RESERVED-000.jpg") else [])
    if not os.path.exists(W + "/slide/SLIDE.json") and subprocess.run(q, env=e, stdout=open(W + "/slide.log", "w"), stderr=subprocess.STDOUT).returncode: raise SystemExit("FAILED slide.py: see " + W + "/slide.log")
    J = json.load(open(W + "/slide/SLIDE.json"))["nets"]; [say(" ", v["line"]) for v in J.values()]; [os.remove(f) for f in (W + "/slide/ink.npy", W + "/slide/ens.npy") if os.path.exists(f)]
    S = [{(c["name"], s[0], s[1], s[2]) for c in v["cuts"] for s in c["slips"]} for v in J.values()]; both = [a for a in S[0] if all(any(a[0] == b[0] and a[1] == b[1] and a[2] < b[3] and b[2] < a[3] for b in s) for s in S[1:])]
    if both: say("  SLIPPED in every ink map there is:", "; ".join(f"{a[0]}: {a[1]} turn from {a[2]:.0f} to {a[3]:.0f} cm" for a in both)); open(W + "/slipped.txt", "w").write("; ".join(f"{a[0]}: {a[1]} turn from {a[2]:.0f} to {a[3]:.0f} cm" for a in both))
    if both and not O.anyway: raise SystemExit(3)
def box():   # the boxes for the numbers and for the slabs; in how many parts must a slab be solved?
    s = slabs(); lo = [min(a[1][k] for a in s) for k in range(3)]; hi = [max(a[1][k] + a[2][k] for a in s) for k in range(3)]; n = json.load(open(W + "/level.json")); o = [0] + [max(lo[k] % 128, lo[k] - 256) for k in (1, 2)]
    d = [-(-hi[0] // 32) * 32] + [min(-(-(hi[k] - o[k] + 256) // 256) * 256, (n[k] - o[k]) // 128 * 128) for k in (1, 2)]; p = [lo[0] - 616 if lo[0] >= 616 else lo[0], lo[1], lo[2]]; q = [hi[0] - p[0] + 544, hi[1] - lo[1] + 4, hi[2] - lo[2] + 4]
    c = max(a[2][1] * a[2][2] for a in s) / 4e9; m = [1 + 14.3 * c * k for k in (372, 220, 168, 144)]; g = O.ram or .9 * ram(); n = O.parts or next((k + 1 for k in range(4) if m[k] <= g), 4)   # GB, measured: 14.3 bytes a cell at the peak
    return o, d, p, q, m[n - 1], n
c3 = lambda v: ",".join(map(str, v))
NODES = lambda: W + "/whole/" + ("P" if O.given else "S")   # the strip's nodes, with the given patches among them
def numbers():
    o, d, p, q, m, _ = box(); w = W + "/whole/"; L = w + "line.txt"; X = ["--umb", L, "--sense", T["sense"]]; P = ["--org", c3(p), "--dim", c3(q)]
    run("strip", U, "strip", W + "/unroll.map", L, "-", w + "S", "--org", c3(o), "--dim", c3(d), "--sense", T["sense"], log=w + "strip.log"); K = NODES()
    if O.given: t = O.given + "/given.txt"; run("given", U, "given", w + "S", O.given, t if os.path.exists(t) else "-", K, *X, "--scale", O.given_scale, log=w + "given.log"); [say("  " + l) for l in [l for l in open(w + "given.log").read().split("\n") if l][-2:]]
    run("pair", U, "pair", K, "-", w + "H", *P, *X, "--cut", 40, "--slabs", W + "/votes", log=w + "pair.log"); run("quick", U, "quick", w + "H.g", w + "H.n", "--held", w + "H.held", log=w + "quick.log")
    g, h = open(w + "H.g", "rb").read(), open(w + "H.held", "rb").read(); i = g.index(b"\n"); _, n, k = g[:i].split(); open(w + "F.g", "wb").write(b"uwv1 %d %d\n" % (int(n), int(k) + len(h) // 16) + g[i + 1:] + h)   # the links kept back for the check belong to the count as well
    run("quick, with the links kept back", U, "quick", w + "F.g", w + "N1.n"); run("loop", U, "loop", K, w + "N1.n", w + "F.g", w + "L", *P, *X, "--mask", W + "/mask32", "--rounds", 6, "--weight", ".1", "--smooth", 1, log=w + "loop.log")
def dense():
    o, d, _, _, m, n = box(); w = W + "/whole/"; say(f"  slabs in {n} part{'s' * (n > 1)}, {m:.0f} GB of memory each")
    for t in range(8):
        r = run("dense", U, "dense", NODES(), w + "L.n", w + "w", "--org", c3(o), "--dim", c3([744] + d[1:]), "--all", W + "/votes", "--umb", w + "line.txt", "--sense", T["sense"], "--phase", W + "/votes", "--coarse", w + "L.f32", "--rise", 10, "--mask", W + "/mask32", "--hold", 32, "--along", 1, "--tail", w + "tail", *(["--parts", n] if n > 1 else []), *(["--ahead", int(O.ram >= 2 * m + 8)] if O.ram else []), log=w + "dense.log", ok=(0, 75, 137, 139, -9, -11), keep="a")
        if r == 0: return
        if r != 75 or "out of memory" in open(w + "dense.log", errors="replace").read()[-2000:]:   # the slab in hand found less memory than there was before: again in a minute, every second time in smaller parts; what is done stays done
            n = min(4, n + t % 2); say(f"  no memory for the slab in hand: once more, in {n} part{'s' * (n > 1)}"); time.sleep(60)
    raise SystemExit("FAILED dense: it hung or found too little memory eight times: see whole/dense.log")
def walk(): run("walk", U, "walk", W + "/whole/w", W + "/whole/line.txt", W + "/votes", "--sense", T["sense"], "--every", 8, log=W + "/whole/walk.txt")
def film():
    r = W + "/whole/rim.txt"; run("list", U, "beyond", W + "/whole/w", "-", "-", "--list", r); L = sorted(set(open(r).read().split("\n")) - {""}); open(r, "w", newline="\n").write("\n".join(L) + "\n")
    p = subprocess.run([os.path.join(HERE, "..", "..", "out", "vcget"), f"{SC}/volumes/{T['scan']}", str(int(T["level"]) + 1), "--list", r, W + "/whole/rim.zarr", "--threads", "48"], capture_output=True, text=True, env={**os.environ, "RESERVED": os.path.join(HERE, "..", "..", "data", "reserved.tsv")}); s = (p.stdout + p.stderr).strip().split("\n")[-1]; say(" ", s[:200])
    if p.returncode not in (0, 3): raise SystemExit("FAILED vcget")   # (3: refused)
    if p.returncode: open(W + "/nofilm.txt", "w").write(s); return   # the scan may not be read here: no film mark, and the README says so
    run("film", U, "beyond", W + "/whole/w", W + "/whole/line.txt", W + "/votes", "--scan", W + "/whole/rim.zarr", log=W + "/whole/film.txt")
def cut():
    if not (O.given or O.cut): say("  no --given, no --cut: no surfaces"); return
    w = W + "/whole/"; run("cut", U, "cut", w + "w", w + "line.txt", W + "/turns", "--sense", T["sense"], "--um", T["um"], *(["--given", NODES(), w + "L.n"] if O.given else []), log=w + "cut.log"); [say("  " + l) for l in [l for l in open(w + "cut.log").read().split("\n") if "uw cut:" in l][-45:]]
def pics():
    import wraps
    s = slabs(); a, b = s[0][1][0], s[-1][1][0] + s[-1][2][0]; os.makedirs(W + "/pics", exist_ok=True); [say(" ", wraps.wraps(U, W + "/whole/w", W + "/votes", W + "/whole/line.txt", int(T["sense"]), z, f"{W}/pics/wraps-z{z:05d}")) for z in (int(a + (b - a) * f) // 2 * 2 for f in (.15, .5, .85))]
def pack():
    import readme
    n = f"dense-9.6um-{O.day}" + ("-RESERVED" if "RESERVED" in T["strip"] else "") + ("-NOT-FOR-TRAINING" if T["train"] != "yes" else ""); D = f"{O.root}/out/{SC}/representations/predictions/windings/{n}"; os.makedirs(D + "/layers", exist_ok=True); L = sorted(f for f in os.listdir(W + "/whole/w.d") if f[0] == "z")
    for f in L:
        if not os.path.exists(f"{D}/layers/{f}"): os.link(f"{W}/whole/w.d/{f}", f"{D}/layers/{f}")
    shutil.copy(W + "/whole/line.txt", D + "/centre-line-z-y-x.txt"); shutil.copy(os.path.join(HERE, "..", "readwind.py"), D + "/readwind.py"); [shutil.copy(f, D) for f in glob.glob(W + "/pics/*.png")]; [shutil.copy(f, D) for f in (W + "/never-train.tsv", W + "/never-train-64.u8.zst", *([W + "/turns/given.tsv"] if O.given else [])) if os.path.exists(f)]
    open(D + "/README.txt", "w", encoding="utf-8", newline="\n").write(readme.text(W, T, O.day, O.note)); F = sorted(os.path.relpath(os.path.join(d, f), D).replace(os.sep, "/") for d, _, fs in os.walk(D) for f in fs if f != "files.tsv")
    with cf.ThreadPoolExecutor(min(N, 8)) as p: H = list(p.map(lambda f: sha(f"{D}/{f}"), F))
    open(D + "/files.tsv", "w", newline="\n").write("path\tbytes\tsha256\n" + "".join(f"{f}\t{os.path.getsize(f'{D}/{f}')}\t{h}\n" for f, h in zip(F, H))); say(f"READY {D} {len(L)} layers {sum(os.path.getsize(f'{D}/{f}') for f in F) / 1e9:.2f} GB")
if __name__ == "__main__":
    O = A.parse_args(); O.root = os.path.abspath(O.root).replace(os.sep, "/"); O.given = O.given and os.path.abspath(O.given).replace(os.sep, "/"); R = [r for r in table(HERE + "/windvol.tsv") if r["scroll"] == O.scroll and (not O.part or r["part"] == O.part)]
    if len(R) != 1: raise SystemExit(f"{len(R)} rows in windvol.tsv for {O.scroll} {O.part or ''}: " + ", ".join(r["part"] for r in R))
    T = R[0]; SC = T["scroll"]; N = O.threads or int(os.environ.get("CORES", 0)) or len(os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count())); U = os.path.abspath(O.uw); W = f"{O.root}/{SC}-{T['part']}"; os.makedirs(W, exist_ok=True); f = W + "/times.tsv"; done = {l.split("\t")[0] for l in open(f)} if os.path.exists(f) else set()
    if T["votes"] == "-": raise SystemExit(f"{SC}: no votes on the server: a new reading by its winding net comes first")
    say(f"{SC} {T['part']}: {T['strip']}, {T['votes']}; {N} threads, {ram():.0f} GB free in memory, {shutil.disk_usage(O.root).free / 1e9:.0f} on the disk")
    for s in STEPS:
        if s not in done:
            if os.path.exists(W + "/sense.txt"): T["sense"] = open(W + "/sense.txt").read()
            say(s); t = time.time(); globals()[s](); open(f, "a").write(f"{s}\t{time.time() - t:.0f}\n")
        if s == O.until: break
