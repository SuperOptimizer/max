"""getvotes.py S SCROLL/representations/predictions/windings/NAME [N 24 [K,K ..]]: a scroll's packed votes from ash2txt to /root/votes/S/home, as run.sh left them (K.dphi.zst ..), each file held against files.tsv; which slab is which K comes from the planes (slabs.tsv, pkg/S-slabs.txt)"""
import sys, os, hashlib, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
S, P = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 24; ONLY = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else None; U = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/" + P + "/"; H = f"/root/votes/{S}/home"; os.makedirs(H, exist_ok=True)
def get(u, n=8):
    for i in range(n):
        try: return urllib.request.urlopen(u, timeout=60)
        except Exception as e: time.sleep(3 * i + 1)
    raise SystemExit("not got: " + u)
T = [l.split("\t") for l in get(U + "slabs.tsv").read().decode().strip().split("\n")]; h = T[0]; zi = next(i for i, x in enumerate(h) if x.strip().startswith("z")); K = {int(l.split()[1]): int(l.split()[0]) for l in open(f"/root/pkg/{S}-slabs.txt") if l.strip()}; F = {r[0]: K[int(r[zi])] for r in T[1:] if ONLY is None or K[int(r[zi])] in ONLY}
L = [l.split("\t") for l in get(U + "files.tsv").read().decode().strip().split("\n")[1:]]; L = sorted([(f, int(n), s) for f, n, s in L if "/" in f and f.split("/")[0] in F], key=lambda v: -v[1])
B = 1 << 24
def part(a):   # one stretch of one file: a long line to the server breaks off now and then, so each is asked for by itself, up to 12 times
    f, o, lo, hi = a
    for i in range(12):
        try:
            b = urllib.request.urlopen(urllib.request.Request(U + f, headers={"Range": f"bytes={lo}-{hi - 1}"}), timeout=60).read()
            if len(b) == hi - lo: d = os.open(o + ".part", os.O_WRONLY | os.O_CREAT); os.pwrite(d, b, lo); os.close(d); return hi - lo
        except Exception: pass
        time.sleep(2 * i + 1)
    raise SystemExit("not got: " + f)
def whole(v):
    f, n, s = v; o = name(f); h = hashlib.sha256()
    with open(o + ".part", "rb") as r:
        while b := r.read(1 << 22): h.update(b)
    if h.hexdigest() != s.strip(): os.remove(o + ".part"); raise SystemExit("wrong: " + f)
    os.replace(o + ".part", o)
name = lambda f: f"{H}/{F[f.split('/')[0]]}.{f.split('/')[1]}"; t = time.time(); print(len(F), "slabs", len(L), "files", sum(v[1] for v in L) / 1e9, "GB", F, flush=True); [os.remove(f"{H}/{k}.sums.txt") for k in F.values() if os.path.exists(f"{H}/{k}.sums.txt")]; L0 = L; L = [v for v in L if not (os.path.exists(name(v[0])) and os.path.getsize(name(v[0])) == v[1])]
with ThreadPoolExecutor(N) as p:
    left = {v[0]: p.map(part, [(v[0], name(v[0]), a, min(a + B, v[1])) for a in range(0, v[1], B)]) for v in L}; b = 0
    for v in L: b += sum(left[v[0]]); whole(v)
for v in L0: open(f"{H}/{F[v[0].split('/')[0]]}.sums.txt", "a").write(f"{v[2].strip()}  {os.path.basename(name(v[0]))}  {v[1]}\n") if v[0].endswith(".zst") else None   # as compact.py wrote them
print(f"VOTES THERE {S}: {b / 1e9:.1f} GB in {time.time() - t:.0f} s", flush=True)
