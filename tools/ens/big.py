"""big.py WIN.tsv SHAPES.json LABDIR ATLAS.lst MIX.lst BOXES OUTDIR [SEED]: the long run's list (docs/ink3d.md): windows.py's windows over all our inked surface with the teachers' mean as labels, ATLAS-30K's patches, hand labels, and a little of Paris 4, each window once.
Left out: a window with under 1,500 known face voxels, or within 2.5 mm of a held-out box (tools/ph2/near.py). FOUR: the sets whose meshes lie on a clear sheet face on half their ground at best get WEAK of the run at the most, their windows with the most face (a filter for the surface, not for letters).
No papyrus of ATLAS holds more than CAP of its windows. NOT: labels that stay out (a pattern). Hand labels are a quarter: by papyrus as the square root of what it has; Paris 4's a twentieth (P4), drawn from both of its kinds: the segments' labels and the published 3D ink map (/root/p4map, inkmap.py).
The order: the windows of one scan go by z, from a place drawn at random and round its end, a little shuffled, and every scan's are spread evenly over the run. So every stretch holds all papyri in their shares, and a scan's chunks are needed for a short time only and can then go (roll.sh).
OUTDIR: big.lst, big-NN.lst (PART windows each), big.tsv (what each part holds)"""
import sys, os, re, collections, json, numpy as np
from multiprocessing import Pool
W, SHP, LAB, ATL, MIX, BOX, OUT = sys.argv[1:8]; SD = int((sys.argv[8:] + ["20261227"])[0]); sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.abspath(__file__)) + "/../ph2"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import near as clear
from reserved import table
from known import known
sys.argv = ["list.py", W, SHP, LAB, OUT + "/none"]; import importlib; L = importlib.import_module("list")
FOUR = ("ens-E0125", "ens-E0211", "ens-E0813", "ens-E0800"); PART = int(os.environ.get("PART", "2400")); HAND, P4, WEAK, CAP, P3, PB = (float(os.environ.get(k, d)) for k, d in (("HAND", ".25"), ("P4", ".05"), ("WEAK", ".2"), ("CAP", ".2"), ("P3", ".17"), ("PB", ".25"))); NOT = re.compile(os.environ.get("NOT", "^$")); VOTES = ("pherc0172-s17", "pherc0172-s45", "pherc0139-w")
TAB = table(os.path.dirname(os.path.abspath(__file__)) + "/../../data/reserved.tsv")
def barred(l):   # (a window whose block, 32 voxels round it, needs a chunk that reaches the scan's first reserved z: fetch.py never asks for one)
    w = l.split()
    if re.search(r"/frag/frag[1-4]/", w[4]): return False
    b = TAB[re.search(r"20\d{12}", w[4])[0]][1]; return b is not None and ((int(w[0]) + int(w[3]) + 31) // 128 + 1) * 128 > b / 2 ** int(w[4].split("/")[-1])
BOXN = re.compile(r"-z\d+-y\d+-x\d+\.zarr$")   # (a label volume made elsewhere, a box of a scroll)
def pap(l): return "p4-map" if "/p4map/" in l else BOXN.sub("", l.split()[7].split("/")[-1]).lower() if BOXN.search(l.split()[7]) else re.sub(r"-(ir|v\d+|fl|nader.*|chen|w|s\d+|fv\d+)$", "", re.sub(r"^(all|ens|atlas)-", "", l.split()[7].split("/")[-1].replace(".zarr", "")))
def own1(l): r = L.one(l); return r[7], r[2], r[0], r[3]
def cached(e, f, X, N=512):   # (KNOWN: a file of what was counted before; precount.py fills it while the volumes are still being made)
    C = os.environ.get("KNOWN", ""); D = {}
    if C and os.path.exists(C):
        for l in open(C):
            try: k, v = json.loads(l); D[k] = v
            except ValueError: pass
    M = [l for l in X if l.strip() not in D]
    for i in range(0, len(M), N):
        r = e.map(f, M[i:i + N], chunksize=8); D.update(zip([l.strip() for l in M[i:i + N]], r))
        if C: open(C, "a").write("".join(json.dumps([l.strip(), v]) + "\n" for l, v in zip(M[i:i + N], r)))
    return [D[l.strip()] for l in X]
if __name__ == "__main__":
    rng = np.random.default_rng(SD); B = clear.boxes(BOX); os.makedirs(OUT, exist_ok=True)
    with Pool(int(os.environ.get("JOBS", "8"))) as e:
        R = cached(e, own1, open(W).read().split("\n")[:-1]); own = [tuple(r) for r in R if r[1] >= 1500]
        A = [l for l in clear.rd(ATL) if not NOT.search(l)] if ATL != "-" else []; K = cached(e, known, A); atl = [(l, k) for l, k in zip(A, K) if k >= 1500]
        ok = lambda X: [x for x, b in zip(X, e.map(BAD, [x[0] for x in X], chunksize=64)) if not b] if X else X
        BAD = __import__("functools").partial(clear.near, B=B)
        n0 = len(own), len(atl); own, atl = ok(own), ok(atl); print(len(R) - n0[0], "own windows and", len(A) - n0[1], "of ATLAS without 1,500 known voxels;", n0[0] - len(own), "and", n0[1] - len(atl), "near a held-out box")
        mix = [l for l in dict.fromkeys(clear.rd(MIX)) if len(l.split()) == 20]; hand = [(l,) for l in mix if "p4-gp25" not in l and not any(v + ".zarr" in l for v in VOTES)]; p4 = [(l,) for l in mix if "p4-gp25" in l] + [(l,) for l in dict.fromkeys(clear.rd(MIX)) if "/p4map/" in l]; hand, p4 = ok(hand), ok(p4)
    m = [len(X) for X in (own, atl, hand, p4)]; own, atl, hand, p4 = ([x for x in X if not barred(x[0])] for X in (own, atl, hand, p4)); print("at a scan's reserved end, left out:", *[a - len(X) for a, X in zip(m, (own, atl, hand, p4))], "(own, ATLAS, hand, Paris 4)")
    par3 = [x for x in atl if BOXN.search(x[0].split()[7])]; atl = [x for x in atl if not BOXN.search(x[0].split()[7])]; par3 = [par3[i] for i in rng.permutation(len(par3))]   # (scrolls that come in boxes: each at most P3 of the run, all of them PB)
    Q = collections.defaultdict(list); [Q[pap(x[0])].append(x) for x in atl]; cap = int(CAP * len(atl)); [rng.shuffle(v) for v in Q.values()]; [print(a, "of ATLAS:", len(v), "windows, cut to", cap) for a, v in Q.items() if len(v) > cap]; atl = [x for v in Q.values() for x in v[:cap]]
    good = [x for x in own if x[2] not in FOUR]; four = sorted((x for x in own if x[2] in FOUR), key=lambda x: -x[1]); T = (len(good) + len(atl)) / (1 - HAND - P4 - WEAK); four = four[:int(WEAK * T)]; b = len(good) + len(atl) + len(four); V = collections.defaultdict(list); [V[pap(x[0])].append(x) for x in par3]; p = min(P3, PB / max(1, len(V))); c = int(p * b / (1 - HAND - P4 - p * len(V))); [print(a, "in boxes:", len(v), "windows, cut to", c) for a, v in V.items() if len(v) > c]; par3 = [x for v in V.values() for x in v[:c]]; T = (b + len(par3)) / (1 - HAND - P4)
    H = collections.defaultdict(list); [H[pap(x[0])].append(x) for x in hand]; [rng.shuffle(v) for v in H.values()]; n = HAND * T; c = 1.
    for _ in range(60): c *= n / max(1, sum(min(len(v), c * len(v)**.5) for v in H.values()))
    hh = [x for v in H.values() for x in v[:int(min(len(v), c * len(v)**.5))]]; pp = [p4[i] for i in rng.permutation(len(p4))[:int(P4 * T)]]
    ALL = [(x[0], k) for k, X in (("own", good), ("four", four), ("atlas", atl), ("paris3", par3), ("hand", hh), ("p4", pp)) for x in X]; G = collections.defaultdict(list)
    for l, k in ALL: w = l.split(); G[w[4]].append((float(w[0]) + int(w[3]) * rng.uniform(-.25, .25), l, k))
    S = []
    for s, X in G.items(): X.sort(key=lambda x: x[0]); r = int(rng.integers(len(X))); X = X[r:] + X[:r]; u = rng.random(); S += [((j + u) / len(X), l, k) for j, (_, l, k) in enumerate(X)]
    S.sort(key=lambda x: x[0]); open(OUT + "/big.lst", "w").write("".join(x[1] + "\n" for x in S)); N = max(1, round(len(S) / PART)); t = open(OUT + "/big.tsv", "w"); ks = ("own", "four", "atlas", "paris3", "hand", "p4"); t.write("part\twindows\t" + "\t".join(ks) + "\tpapyri\tthe largest\n")
    for p in range(N):
        X = S[p * PART:(p + 1) * PART if p < N - 1 else None]; open(f"{OUT}/big-{p:02d}.lst", "w").write("".join(x[1] + "\n" for x in X)); c = collections.Counter(x[2] for x in X); q = collections.Counter(pap(x[1]) for x in X); t.write(f"{p}\t{len(X)}\t" + "\t".join(str(c[k]) for k in ks) + f"\t{len(q)}\t{q.most_common(1)[0][0]} {q.most_common(1)[0][1]}\n")
    t.close(); q = collections.defaultdict(collections.Counter)
    for _, l, k in S: q[pap(l)][k] += 1
    for a, c in sorted(q.items()): print("%-16s %6d  " % (a, sum(c.values())), dict(c))
    print(len(S), "windows,", N, "parts;", {k: sum(x[2] == k for x in S) for k in ks}, "; own %.0f cm2, the four %.0f cm2" % (sum(x[3] for x in good), sum(x[3] for x in four)))
