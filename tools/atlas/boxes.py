"""boxes.py DIR OUT AIR URL: a planned strip (strip.py's DIR) as box files for the rented cards: OUT/BOX.npz (strip.py's box()) and OUT/../pieces.txt, a line a box (NNN-BOX, {url, sha256, size}, chunks), in the order they are to be read: the columns of boxes along the scroll by the middle of their ground on the strip, the core first; in each the middle of the scroll's height first, so that whole-height stretches of the inner strip are done early and torn outer turns last. AIR: the scroll's threshold between papyrus and air, one for all machines. URL: the folder the files will lie in"""
import collections, hashlib, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strip
def one(a):
    d, L, air, f = a; s = strip.Strip(d); b = strip.box(s, L, {s.J["scroll"]: air}); open(f + ".t", "wb").write(b); os.replace(f + ".t", f); return hashlib.sha256(b).hexdigest(), len(b)
def main():
    D, O, AIR, U = sys.argv[1:5]; P = json.load(open(D + "/plan.json")); B, G = collections.defaultdict(list), collections.defaultdict(list); os.makedirs(O, exist_ok=True)
    xy = lambda b: b[b.index("-y") + 1:]
    for c in P: B[c["box"]].append(c); G[xy(c["box"])] += [(t["row"] % 1000000, t["a"]) for t in c["t"]]
    def mid(v): v = np.array(sorted(v)); w = v[:, 1].cumsum(); return v[np.searchsorted(w, w[-1] / 2), 0]
    M = {k: mid(v) for k, v in G.items()}; z = lambda b: int(next(q for q in b.split("-") if q[0] == "z")[1:]); Z = np.median([z(b) for b in B]); R = sorted(B, key=lambda b: (M[xy(b)], abs(z(b) - Z), b)); out = open(os.path.join(O, "..", "pieces.txt"), "w", newline="\n")
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "6"))) as e:
        for i, (b, (h, n)) in enumerate(zip(R, e.map(one, [(D, B[b], float(AIR), f"{O}/{b}.npz") for b in R]))): out.write(f"{i:03d}-{b}\t{json.dumps(dict(url=U.rstrip('/') + '/' + b + '.npz', sha256=h, size=n))}\t{len(B[b])}\n")
    print(len(R), "boxes", sum(os.path.getsize(f"{O}/{b}.npz") for b in R) // 10 ** 6, "MB; first", R[:4])
if __name__ == "__main__": main()
