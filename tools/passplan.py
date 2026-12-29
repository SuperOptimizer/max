"""passplan.py TRAIN.tsv LIST.tsv LOG STEP TOTAL...: passes over each item's cells: so far (crops drawn up to STEP) and by the end, if LIST is drawn from STEP to each TOTAL. LOG: the trainer's, for the cells it takes and holds out"""
import os; import re, sys
from collections import Counter
sys.path.insert(0, os.path.expanduser("~/ink/max/tools")); S = int(sys.argv[4]); R = {}
for l in open(sys.argv[1]):
    r = l.split("\t")
    if r[0].isdigit() and int(r[0]) <= S: R[int(r[0])] = r[5]
n = Counter(R.values()); W = {w[0]: float(w[5]) for w in (l.split("\t") for l in open(sys.argv[2], encoding="utf8")) if len(w) > 6}; T = sum(W.values()); C = {m[1]: (int(m[2]), int(m[3])) for m in re.finditer(r"train: (\S+): (\d+) cells, (\d+) more held out", open(sys.argv[3]).read())}
print("item\tcells\theld out\tshare %\tpasses so far" + "".join(f"\tby {t}" for t in sys.argv[5:])); L = [k for k in W if not k.endswith("-maps")]
for k in W: print(f"{k}\t{C[k][0]}\t{C[k][1]}\t{100 * W[k] / T:.2f}\t{n[k] / C[k][0]:.2f}" + "".join(f"\t{n[k] / C[k][0] + W[k] / T * (int(t) - S) / C[k][0]:.2f}" for t in sys.argv[5:]))
c = sum(C[k][0] for k in L); s = sum(W[k] for k in L) / T; print(f"all labels\t{c}\t{sum(C[k][1] for k in L)}\t{100 * s:.1f}\t{sum(n[k] for k in L) / c:.2f}" + "".join(f"\t{sum(n[k] for k in L) / c + s * (int(t) - S) / c:.2f}" for t in sys.argv[5:])); print("steps for one pass over all labels at this share:", round(c / s), "; until every item but the slowest three has had one:", sorted(round((C[k][0] - n[k]) / (W[k] / T)) + S for k in L)[-4:])
