"""adapt.py SCROLL: /root/SCROLL as a working folder of the Paris 3 line for another scroll: a copy of max with Paris 3's constants replaced (each replacement must be found), slabs.txt, umb0.txt, mask.bin. SCROLL.json: url (packed scan, level 0), raw (plain zarr), q (side of a packed file), shape, bar (first barred z), base (z y x of slab 0). Nothing whose z range comes to the bar is asked for: shards, chunks, slabs. "upto" (a multiple of 128, the side of a chunk; at most the bar; prepopen.py's "rows"): of the packed files that reach across the bar the rows of chunks below "upto" are read too (scanget.py's end), and a slab may reach over it: there its box is empty"""
import sys, os, json, shutil, re
S = sys.argv[1]; R = os.environ.get("ROOT", "/root"); C = json.load(open(f"{R}/pkg/{S}.json")); D = f"{R}/{S}"; os.makedirs(D, exist_ok=True); B = C["base"]; HC = 710
if not os.path.exists(D + "/max"): shutil.copytree(R + "/max", D + "/max", ignore=shutil.ignore_patterns("out", ".git"))
P = D + "/max/tools/bench/p3/"
def sub(f, pairs):
    t = open(P + f, encoding="utf-8").read()
    for a, b in pairs:
        if a not in t: raise SystemExit(f"adapt: {f}: not found: {a}")
        t = t.replace(a, b)
    open(P + f, "w", encoding="utf-8").write(t)
base = [("11944", str(B[0]))]
for f in ("getraw.py", "gritmask.py", "gritwatch.py", "doubt.py", "hardpairs.py", "wholebox.py"): sub(f, base)
sub("steplinks.py", [("5972", str(B[0] // 2))])
top = max(int(l.split()[1]) for l in open(f"{R}/pkg/{S}-slabs.txt")) + HC
UP = C.get("upto", 0)
if UP and (UP % 128 or UP > C["bar"]): raise SystemExit("adapt: upto is no border of rows below the bar")
if top > C["bar"] and not UP: raise SystemExit("adapt: a slab reaches the bar")
sub("whole9.py", [("11944", str(B[0])), ("2688, 704", f"{B[1]}, {B[2]}"), ("Q = 512", f"Q = {C['q']}"), ("min(z + HC - 1, 17104)", "(z + HC - 1)"), ("min(y + ny - 1, 10600)", f"min(y + ny - 1, {C['shape'][1] - 1})"), ("min(x + nx - 1, 10600)", f"min(x + nx - 1, {C['shape'][2] - 1})"),
    ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/2/", C["url"]),
    ("def shard(k):\n", f"def shard(k):\n    if {'k[0] * Q >= %d' % UP if UP else '(k[0] + 1) * Q > %d' % C['bar']}: die(f'shard {{k}} comes to the bar')\n"),
    *([("lambda k: shard(k), die)", f"lambda k: shard(k), die, {UP})")] if UP else []),
    ('d, "--overlap", "38", "--shift", f"0,{s[1]},{s[2]}"]', 'd, "--overlap", "38", "--shift", f"0,{s[1]},{s[2]}", "--org", f"{z + s[0] + 154 * a},{y},{x}", "--where", "mask.bin"]'),
    *([("shutil.disk_usage(\"/root\").free < 95e9", "shutil.disk_usage(\"/root\").free < 45e9")] if C.get("stream") else [("any(T[n][0] < (j + 1) * Q and j * Q < T[n][0] + HC for n in K) or SC.drop(j)", "pass")]),   # the scan below the bar fits the disk: nothing is fetched twice; "stream": 1 in SCROLL.json: it does not, planes go when no coming slab reads them
    ('"--sense", "-1"', '"--sense", sense()'), ("def rows(g):", 'def sense():\n    while not os.path.exists("w/sense") or not open("w/sense").read().strip(): time.sleep(3)   # -1 or 1: set once, after the first grid was read both ways\n    return open("w/sense").read().strip()\ndef rows(g):'), ("def plan():\n", "def plan_p3():\n"),
    ("def ahead(k):", '''def plan():
    lo, hi, k0 = min(T), max(T), int(os.environ["K0"]); a, b = int(os.environ.get("RLO") or lo), int(os.environ.get("RHI") or hi); k0 = min(max(k0, a), b)   # RLO .. RHI: only these slabs, with the layers of their neighbours: a scroll read on several machines
    P = [("t", k0, 0, 4)] + ([("t", k0 - 1, 3, 4)] if k0 > lo else []) + ([("t", k0 + 1, 0, 1)] if k0 < hi else []) + [("v", k0, [("d", k0, {0, 3})])]
    if os.environ.get("ONE"): return P
    for k in range(k0 + 1, b + 1): P += [("t", k, 0, 4)] + ([("t", k + 1, 0, 1)] if k < hi else []) + [("v", k, [("d", k, {3} if k < hi else set()), ("d", k - 1, {0} if k - 1 == k0 else set())])]
    for k in range(k0 - 1, a - 1, -1): P += [("t", k, 0, 4)] + ([("t", k - 1, 3, 4)] if k > lo else []) + [("v", k, [("d", k, {0} if k > lo else set()), ("d", k + 1, set())])]
    return P
def ahead(k):''')])
sub("onepiece.py", [("{B}/{L}/", "{B}/{L - 2}/"), ("K = [(k >> 20,", f"K = K[((K >> 20) + 1) * (128 << (L - 2)) <= {C['bar']}]; K = [(k >> 20,")])   # the tools' level 2 is this scan's level 0
um = C.get("um", 9.362)
if um != 9.362:   # the tools count in cells and pixels and tell millimetres with 9.362 um a voxel; this scan's is another
    for f in sorted(os.listdir(P)):
        if f.endswith(".py"): t = open(P + f, encoding="utf-8").read(); u = re.sub(r"(?<![\d.])\.0749(?!\d)", f"{8e-3 * um:.5f}", re.sub(r"(?<![\d.])\.018724(?!\d)", f"{2e-3 * um:.6f}", re.sub(r"(?<![\d.])18\.724(?=e-)", f"{2 * um:.4f}", re.sub(r"(?<![\d.])9\.362(?=e-|\b(?!um))", f"{um:.4f}", t)))); u == t or open(P + f, "w", encoding="utf-8").write(u)
for a in ("bin", "w.pt.zst", "wsm-dec8.set", "cut1e-9.npz", "tozarr.py", "jprep.py", "pkg"): os.path.islink(f"{D}/{a}") or os.path.exists(f"{D}/{a}") or os.symlink(f"{R}/{a}" if a != "jprep.py" else f"{R}/pkg/jprep.py", f"{D}/{a}")
for a in ("home", "logs", "w", "boxes", "J"): os.makedirs(f"{D}/{a}", exist_ok=True)
for a, b in (("slabs.txt", "-slabs.txt"), ("umb0.txt", "-umb.txt"), ("mask.bin", "-mask.bin")): shutil.copy(f"{R}/pkg/{S}{b}", f"{D}/{a}")
left = [f for f in os.listdir(P) if f.endswith(".py") and "PHercParis3" in open(P + f, encoding="utf-8").read()]; print("adapted", S, "scan read up to z", top, "bar", C["bar"], "| tools that still name Paris 3 (not used here):", *left)
