# mkL.py: the long run's list, v/L.lst: v/fine-old.lst's real boxes and all that v3 read afresh, less those without turns, those within 1 mm of a judged unseen box (that stays unseen), and PHerc1585p within 3 mm of its r3; the drawn windows keep their tenth
import glob, os, re, collections, numpy as np
J = "/root/spot/job/"
def head(p):
    b = open(p, "rb").read(1500).decode("latin1"); g = lambda k: [int(x) for x in re.search(rf"\n{k} (\d+) (\d+) (\d+)", b).groups()]; s = re.search(r"\nreal (\S+)", b)[1]; um = float(re.search(r"um ([\d.]+)", b)[1])
    return s, um, np.array(g("at"), float), np.array(g("n"), float), "\nturns " in b, "ph\0" in b
def gap(a, n, b, m): return float(np.sqrt((np.maximum(np.maximum(a - b - m, b - a - n), 0) ** 2).sum()))
U = [head(l.strip()) for l in open(J + "v/unseen.lst")]; C = collections.Counter(); ok = []
for p in sorted(glob.glob(J + "v/fresh/*.syn")):
    s, um, a, n, t, ph = head(p); why = "taken"
    if not (t and ph): why = "no turns"
    elif any(q[0] == s and gap(a, n, q[2], q[3]) * um < 1000 for q in U): why = "within 1 mm of a judged box"
    elif "PHerc1585p" in s and gap(a, n, np.array([4864, 3968, 3200.]), np.full(3, 384.)) * um < 3000: why = "1585p r3"
    C[why] += 1
    if why == "taken": ok.append(p)
L = open(J + "v/fine-old.lst").read().split("\n"); i = next(k for k, l in enumerate(L) if l.startswith("share 0.1")); assert L[0] == "share 0.9"
open(J + "v/L.lst", "w").write("\n".join(L[:i] + ok + L[i:])); print(dict(C), "old", i - 1, "drawn", sum(l != "" for l in L[i + 1:]))
print(collections.Counter(os.path.basename(p).split("-")[0] for p in ok if any(s in p for s in ("0125", "0175B", "0257", "0268", "0483A", "0490", "0813", "1203", "0846A", "1218", "0332"))), "of the judges' scrolls (must be none)")
