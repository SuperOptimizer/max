# getlow.py SCROLL VOTENAME: the public votes of a contest scroll's lower part back to the names of the packed slabs: slabNN/X -> votes/SCROLL/home/-NN.X, sums checked; what is there whole stays
import urllib.request, hashlib, os, sys, time
from concurrent.futures import ThreadPoolExecutor
S, V = sys.argv[1:3]; U = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc{S}/representations/predictions/windings/{V}/"; H = f"/root/votes/{S}/home/"; os.makedirs(H, exist_ok=True)
L = [l.split("\t") for l in urllib.request.urlopen(U + "files.tsv", timeout=60).read().decode().strip().split("\n")[1:]]; L = [l for l in L if l[0].startswith("slab") and "/" in l[0]]
N = len({l[0].split("/")[0] for l in L})   # slab00 is the lowest, slab(N-1) is slab 0
def one(l):
    p, n, h = l; s, f = p.split("/"); o = H + str(int(s[4:]) - N + 1) + "." + f
    if f == "sense": return "skip"
    for i in range(8):
        try:
            if not (os.path.exists(o) and os.path.getsize(o) == int(n)):
                with urllib.request.urlopen(U + p, timeout=120) as r, open(o + ".part", "wb") as g:
                    while b := r.read(1 << 22): g.write(b)
                os.replace(o + ".part", o)
            if hashlib.sha256(open(o, "rb").read()).hexdigest() == h: return "ok"
            os.remove(o)
        except Exception as e: time.sleep(5 * (i + 1))
    return "BAD " + p
R = list(ThreadPoolExecutor(12).map(one, L)); print(len(L), "files", R.count("ok"), "ok", R.count("skip"), "skipped", [r for r in R if r.startswith("BAD")], "GETLOW ENDS")
