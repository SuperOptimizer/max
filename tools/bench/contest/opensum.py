"""opensum.py DIR: opencut.py's open-K.txt files of a scroll put together: +1 less -1, weight a block, over all slabs, in errors"""
import sys, re, glob, os
for m in ("all", "far"):
    t = v = 0; L = []
    for f in sorted(glob.glob(sys.argv[1] + "/open-*.txt"), key=lambda p: int(re.search(r"open-(-?\d+)\.txt", p)[1])):
        k = int(re.search(r"open-(-?\d+)\.txt", f)[1])
        for l in open(f):
            if l.startswith(m) and (q := re.search(r"\+1 less -1 a block (-?\d+) \+- (\d+)", l)): t += int(q[1]); v += int(q[2]) ** 2; L.append(f"{k}: {q[1]}+-{q[2]}")
    print(m, f"{t / max(v, 1) ** .5:+.1f} errors for +1;", ", ".join(L))
