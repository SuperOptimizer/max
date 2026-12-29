"""mkp4.py BASE.tsv OUT.tsv LINE.tsv: the merged Paris 4 labels take the place of item p4: 25 % of the crops, the teachers' maps 15 % as before, so Paris 4 is 40 %; the others share the rest by cm2"""
import sys
R = [l.rstrip("\n").split("\t") for l in open(sys.argv[1], encoding="utf8")]; w = [l.rstrip("\n").split("\t") for l in open(sys.argv[3], encoding="utf8") if l.strip() and l[0] != "#"]; assert len(w) == 1; w = w[0]
S = sum(float(r[5]) for r in R if r[0] not in ("p4", "p4-maps")); k = [r[0] for r in R].index("p4"); o = R[k]; assert "holdout-p4" in o[4]
R[k] = [o[0], o[1], o[2], "-" if o[3] == "-" else o[3], o[4], f"{S * .25 / .6:.2f}", o[6], w[7], w[8], o[9]]
[r for r in R if r[0] == "p4-maps"][0][5] = f"{S * .15 / .6:.2f}"; T = sum(float(r[5]) for r in R)
open(sys.argv[2], "w", newline="\n", encoding="utf8").write("\n".join("\t".join(r) for r in R) + "\n"); print({r[0]: round(100 * float(r[5]) / T, 1) for r in R}); print(R[k])
