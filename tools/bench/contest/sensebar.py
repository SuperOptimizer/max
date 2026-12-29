"""sensebar.py DIR SENSE: is a scroll's sense of winding settled? DIR holds senseall.txt (senseall.sh: every slab solved with either sense) and open-K.txt (opensense.sh: every slab solved as an open band). For each test over all slabs two figures: the sum in the slabs' own errors, and the sum in an error taken from the scatter between the slabs (mean over its standard error). The bar, 29 December 2026: the first test says SENSE by 3 or more by scatter, or the open band over all its slabs does. A single slab can be wrong by 8 of its own errors (PHerc0483B, slab -4), so few slabs decide nothing. Ends with one line: SENSE PASSED or SENSE NOT CLEAR; exit 0 or 1"""
import sys, re, glob, os, json
D, S = sys.argv[1], int(sys.argv[2]); out = {}
def fig(v):   # slabs with an error of 30 and less are empty ones
    v = [x for x in v if x[2] > 30]; n = len(v); T = sum(x[1] for x in v); own = T / max(sum(x[2] ** 2 for x in v), 1) ** .5; m = T / max(n, 1)
    s = T / (n * sum((x[1] - m) ** 2 for x in v) / (n - 1)) ** .5 if n > 3 else 0.; return n, own, s, sum(x[1] < 0 for x in v)
f = os.path.join(D, "senseall.txt")
if os.path.exists(f):
    t = open(f).read(); r = re.search(r"as read \((-?1)\)|THE OTHER SENSE \((-?1)\)", t); q = 0 if not r else int(r[1]) if r[1] else -int(r[2])   # what the solves were made with; positive: for it
    v = [(int(a), int(b) * q * S, int(c)) for a, b, c in re.findall(r"slab (-?\d+): the other sense misses ([+-]\d+) \+- (\d+)", t)]; n, own, s, a = fig(v); out["both"] = [n, round(own, 1), round(s, 1), a]
    print(f"solved with either sense, {n} slabs: for {S:+d} by {own:.1f} of the slabs' own errors, {s:.1f} by their scatter; {a} slabs lean against it")
v = []
for p in glob.glob(os.path.join(D, "open-*.txt")):
    m = re.search(r"^all.*\+1 less -1 a block (-?\d+) \+- (\d+)", open(p).read(), re.M)
    if m: v.append((int(re.search(r"open-(-?\d+)\.txt", p)[1]), int(m[1]) * S, int(m[2])))
if v: n, own, s, a = fig(v); out["open"] = [n, round(own, 1), round(s, 1), a]; print(f"open band, {n} slabs: for {S:+d} by {own:.1f} of the slabs' own errors, {s:.1f} by their scatter; {a} slabs lean against it")
json.dump(out, open(os.path.join(D, "sensebar.json"), "w")); ok = any(o[0] > 3 and o[2] >= 3 for o in out.values())
print("SENSE PASSED" if ok else "SENSE NOT CLEAR"); sys.exit(0 if ok else 1)
