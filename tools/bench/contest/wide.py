"""wide.py SCROLL SENSE FROM..TO[,FROM..TO..] PER FIRST(a:lo:hi) LETTERS: chains of about PER first pieces of work for the slabs named (reading outwards from the first piece), a line each as spot.py wants them; weight: area of the slabs' boxes over the first piece's, and .2 a chain for the neighbour's layer and the last vote"""
import sys, os
S, SE, R, PER, F = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5]; LT = list(sys.argv[6]); D = [list(map(float, l.split())) for l in open(f"{os.path.dirname(os.path.abspath(__file__))}/{S}-slabs.txt") if l.strip() and l[0] != "#"]
A = {int(d[0]): d[3] * d[5] for d in D}; a, lo, hi = F.split(":"); w0 = sum(A[k] for k in range(int(lo), int(hi) + 1)); out = []
for r in R.split(","):
    x, y = map(int, r.split("..")); ks = list(range(x, y + 1)); ks = ks if x > int(hi) else ks[::-1]; T = sum(A[k] for k in ks) / w0; m = max(1, round(T / PER)); C, c, s = [], [], 0.
    for k in ks:
        c.append(k); s += A[k] / w0
        if s >= T / m * (len(C) + 1) - .1 or k == ks[-1]: C.append(c); c = []
    out += [(min(c), max(c)) for c in C if c]
assert len(out) <= len(LT), "letters"
for (x, y), l in zip(out, LT): print(f'{l}\t{{"scroll": "{S}", "from": {x}, "to": {y}, "sense": {SE}}}\t{sum(A[k] for k in range(x, y + 1)) / w0 + .2:.2f}')
