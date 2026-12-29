"""mk2.py BASE.tsv OUT.tsv LINE.tsv...: adds items to a run's list at the same share a cm2 (tools/longlist.py), the teachers' maps kept at 15 %"""
import re, sys
R = [l.rstrip("\n").split("\t") for l in open(sys.argv[1], encoding="utf8")]; T = R.pop(); assert T[0] == "p4-maps"
for f in sys.argv[3:]:
    for l in open(f, encoding="utf8"):
        if l[0] == "#" or not l.strip(): continue
        w = l.rstrip("\n").split("\t"); a = re.search(r"ink ([\d.]+) blank ([\d.]+) cm2, (\d+) cells", w[7]); p = lambda s: ",".join("/root/lab/" + q for q in s.split(",")) if s != "-" else s; assert "1451" not in w[1] + w[8] and w[0] not in [r[0] for r in R]
        w[1], w[4], w[8] = p(w[1]), p(w[4]), p(w[8]); w[5] = f"{float(a[1]) + float(a[2]):.2f}"; R.append(w)
S = sum(float(r[5]) for r in R); T[5] = f"{S * .15 / .85:.2f}"; open(sys.argv[2], "w", newline="\n", encoding="utf8").write("\n".join("\t".join(r) for r in R + [T]) + "\n"); print({r[0]: round(85 * float(r[5]) / S, 1) for r in R})
