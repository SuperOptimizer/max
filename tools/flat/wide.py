"""wide.py plan [BOXES [PIECES [FEW]]]     the wide ground of docs/flat-ink.md: for each strip that three readers have read, BOXES (40) of its boxes drawn over its whole length and height (every box as likely as its file is large, evenly along the list by z, y, x), PIECES by lot in each; a line `SCROLL UNWRAP BOX PIECES` to stdout for `cut.py`, the lines of all strips mixed.
wide.py list OUT.lst ROLE=FOLDER ..    the training list of the banks in the FOLDERs: a scroll's share of the windows goes by the square root of its ground, at most TOP (.12) of all, a blank one at most .03; the banks of a scroll share by their ground. Prints cm2 and share."""
import glob, math, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
A = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; H = os.path.dirname(os.path.abspath(__file__)); BLANK = {"0175A"}
# scroll: unwrap, bar (first barred z of the scan the strip lies on; cut.py asks again, piece by piece), pieces a box
S = {"0125": ("max-unroll-20261228-vctomo", 1), "0139": ("max-unroll-20261228-vctomo", 1), "0175A": ("max-unroll-20261228", .5), "0211": ("max-unroll-20261227-vctomo", 1), "0257": ("max-unroll-20261228-vctomo", 1), "0358": ("max-unroll-20261227", 1), "0800": ("max-unroll-20261229", 1.7), "0814": ("max-unroll-20261228-vctomo", 1), "0826": ("max-unroll-20261228", 1), "1203": ("max-unroll-20261228-vctomo", 1.7), "1447": ("max-unroll-20261227-vctomo", 1), "1545": ("max-unroll-20261228", 1)}
def plan(n=40, k=45, few=None):
    out = []
    for s, (u, f) in S.items():
        if s not in os.environ.get("ONLY", s).split(): continue
        b = f"{A}PHerc{s}/representations/predictions/ink/reader-v3-v4-studio-{u}/boxes/"; F = sorted(set(re.findall(rf'href="(PHerc{s}-z\d+-y\d+-x\d+)\.npz"', urllib.request.urlopen(b, timeout=60).read().decode()))); m = set(re.findall(rf'href="(PHerc{s}-z\d+-y\d+-x\d+)-\d+\.parquet"', urllib.request.urlopen(b[:-6] + "maps/", timeout=60).read().decode())); F = [x for x in F if x in m]; size = lambda x: int(urllib.request.urlopen(urllib.request.Request(b + x + ".npz", method="HEAD"), timeout=60).headers["Content-Length"])
        with ThreadPoolExecutor(8) as ex: w = np.array(list(ex.map(size, F)), float)
        c = np.cumsum(w) / w.sum(); g = np.random.default_rng(int(re.sub(r"\D", "", s))); q = sorted(set(np.searchsorted(c, (np.arange(n) + g.random()) / n).tolist())); print(s, len(F), "boxes,", len(q), "drawn", file=sys.stderr); out += [(i / len(q), s, u, F[j].split("-", 1)[1], int(k * f)) for i, j in enumerate(g.permutation(q))]
    for _, *l in sorted(out): print(*l)
SCAN = {"0125": "20261223220532", "0139": "20261223220525", "0257": "20261223202814", "0358": "20261223203033", "0826": "20250821151701", "1545": "20250821151648"}   # the scans that the strips of S lie on, where a band is
def bands():
    """scroll -> which of these places (z y x in voxels of the strip's scan) lie in the band of data/scribble-bands.tsv, where a person's lines are to judge the nets, or within 2.5 mm and half a piece (3 mm) of it"""
    sys.path.insert(0, H + "/.."); import forbid; M = forbid.joined(); O = {}
    for w in forbid.rows(H + "/../../data/scribble-bands.tsv"):
        n = w["scroll"][5:]
        if n not in SCAN: continue
        m = np.eye(3, 4) if SCAN[n] == w["scan"] else np.array(M[w["scroll"]][SCAN[n]][w["scan"]]); g = 5500 / float(w["um"]) + 15; O[n] = lambda q, m=m, a=float(w["z0"]) - g, b=float(w["z1"]) + g: (lambda z: (z > a) & (z < b))(q @ m[0, :3] + m[0, 3])
    return O
def lst(out, *R):
    B = {}; Z = bands(); no = {}; TOP = float(os.environ.get("TOP", ".12"))
    for r in R:
        role, d = r.split("=")
        for f in sorted(glob.glob(d + "/*.tsv")):
            if not os.path.exists(f[:-3] + "idx"): continue
            L = [l.split("\t") for l in open(f).read().splitlines()[1:]]; n = os.path.basename(f).split("-")[0]
            if role == "train" and n in Z and "-at" not in f:   # (a byte a piece: 1, never taught; the count of its squares begins anew)
                k = Z[n](np.array([l[2:5] for l in L], float)); b = k.astype("u1").tobytes(); g = f[:-3] + "no"; no[n] = no.get(n, 0) + sum(float(l[5]) for l, i in zip(L, k) if i); L = [l for l, i in zip(L, k) if not i]
                if (open(g, "rb").read() if os.path.exists(g) else None) != b:
                    open(g, "wb").write(b); s_ = f[:-3] + "sq"; os.path.exists(s_) and os.remove(s_)
            a = sum(float(l[5]) for l in L); B.setdefault(n, []).append((os.path.abspath(f)[:-4], role, a, sum(float(l[5]) * float(l[6]) for l in L), len(L)))
    A_ = {n: sum(b[2] for b in v) for n, v in B.items()}; w = {n: math.sqrt(a) for n, a in A_.items()}; cap = {n: .03 if n in BLANK else TOP for n in w}; s = {n: 0. for n in w}; free = set(w); left = 1.
    while free:   # (what a capped scroll leaves goes to the others, by the same rule)
        t = sum(w[n] for n in free); over = {n for n in free if left * w[n] / t > cap[n]}
        if not over: s |= {n: left * w[n] / t for n in free}; break
        for n in over: s[n] = cap[n]
        free -= over; left = 1 - sum(s[n] for n in w if n not in free)
    with open(out, "w") as f:
        for n, v in sorted(B.items()):
            for b, role, a, i, k in v:
                if a > 0: f.write(f"{b} {role} {s[n] * a / A_[n]:.8f}\n")
    print("scroll    banks  pieces  cm2 read  over .5 %   share of the windows %")
    for n, v in sorted(B.items()): print(f"{n:14s} {len(v):4d} {sum(b[4] for b in v):6d} {A_[n]:8.0f} {100 * sum(b[3] for b in v) / max(A_[n], 1e-9):8.1f} {100 * s[n]:12.1f}")
    print("left out for the bands of data/scribble-bands.tsv, cm2:", {n: round(a) for n, a in sorted(no.items())}); print(f"all {len(B):3d} scrolls, {sum(A_.values()):.0f} cm2")
if __name__ == "__main__": plan(*map(int, sys.argv[2:])) if sys.argv[1] == "plan" else lst(*sys.argv[2:])
