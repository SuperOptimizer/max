"""mk.py OUT [no-frag]: the long run's list from items-train.tsv: shares by labelled area (ink + blank, cm2, from the item's own text), the teachers' maps 15 % of the whole"""
import os; import re, sys
R = []; S = 0
for l in open(os.path.expanduser("~/labels/data/items-train.tsv"), encoding="utf8"):
    if l[0] == "#" or not l.strip(): continue
    w = l.rstrip("\n").split("\t"); a = re.search(r"ink ([\d.]+) blank ([\d.]+) cm2, (\d+) cells", w[7]); ar = float(a[1]) + float(a[2]); assert not re.search("1451|46527.zarr|w029.zarr|[Pp]aris3", w[1] + w[8])
    if "no-frag" in sys.argv and w[0].startswith("frag"): continue
    p = lambda s: ",".join("/root/lab/" + q for q in s.split(",")) if s != "-" else s
    w[1], w[4], w[8] = p(w[1]), p(w[4]), p(w[8]); w[5] = f"{ar:.2f}"
    if w[0] == "0814": w[4] = "/root/lab/data/holdout-0814.tsv"
    S += ar; R.append((w, ar, int(a[3])))
T = S * .15 / .85; N = 100000
for w, ar, c in R: print(f"| {w[0]} | {ar:.1f} | {100 * ar / (S + T):.1f}% | {c} | {N * ar / (S + T) / c:.1f} |")
o = ["\t".join(w) for w, _, _ in R] + [f"p4-maps\t/root/p4/ct/2\t/root/p4/sAq/1,/root/p4/v3q/2\t/root/p4/ct/5\t/root/lab/data/holdout-p4.tsv\t{T:.2f}\t9.6\tscroll:PHercParis4 20260411134726, the two teachers' maps"]
open(sys.argv[1], "w", newline="\n").write("\n".join(o) + "\n"); print("teachers", round(T, 1), "sum", round(S + T, 1))
