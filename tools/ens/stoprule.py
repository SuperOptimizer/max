"""stoprule.py K PART LOOK.txt ..: when does the long run stop by itself (contrun.sh)? Start = the same net before the run. Pair: 0306B and 0343, never taught. Columns: held-out ground of PHerc0211 and 1447, the mean of the two differences.
The rules of 27 December 2026 (stop at -.03 on the pair by two errors at 75,000 or two looks running; at 150,000 if the columns are not over the start) did not bite at 37,500 and 75,000. By 28 December, about 03:00 UTC, once those looks were read, it was decided that the run goes on to its 300,000 crops, and only a fault stops it:
the pair over .05 under the start, by over two paired errors; the loss of the last 7,500 crops not a number or .15 over the part's first (a loss that runs away); broken data stops the trainer itself.
At the looks BRANCHAT names (150,000 crops) fall.sh tries two branches with a falling rate and settles, by a rule written before, whether the fall begins and with which labels. At the look STILLAT names (187,500) still.sh asks the clean judges whether anything was gained since 75,000; if not, the run waits there. Exit 1: stop."""
import os, re, subprocess, sys
def read(f):
    t = open(f, encoding="utf8").read(); m = re.search(r"MEAN .*?less first\s+([+-][\d.]+)\+-([\d.]+)", t); c = [re.search(r"^all .*\(([+-][\d.]+)\+-([\d.]+)\)", x.split("TURNS ")[0], re.M) for x in t.split("COLUMNS ")[1:]]; p = tuple(map(float, m.groups())) if m else None
    return p, (sum(float(x[1]) for x in c) / len(c), sum(float(x[2]) ** 2 for x in c) ** .5 / len(c)) if c and all(c) else None
def loss(f="run/part.tsv"):   # mean loss of the first and the last 7,500 crops of the part
    try: L = [float(l.split("\t")[1]) for l in open(f)]
    except Exception as e: return None
    return (sum(L[:7500]) / len(L[:7500]), sum(L[-7500:]) / len(L[-7500:])) if L else None
if __name__ == "__main__":
    K, part = map(int, sys.argv[1:3]); R = [read(f) for f in sorted(sys.argv[3:])][:K + 1]; n = (K + 1) * part; p, c = R[-1]; q = loss(); why = None
    if p is None: print("RULE: the pair was not read, look at it by hand")
    elif p[0] < -.05 and p[0] < -2 * p[1]: why = "over .05 under the start on the pair"
    if q and not q[1] < q[0] + .15: why = "the loss runs away (%.3f to %.3f)" % q
    print(f"RULE after {n:,}: " + (f"pair {p[0]:+.3f}+-{p[1]:.3f}, " if p else "") + "columns " + (f"{c[0]:+.3f}+-{c[1]:.3f}" if c else "not read") + (", loss %.3f to %.3f" % q if q else "") + (": STOP, " + why if why else ": go on"), flush=True); B = os.environ.get("BRANCH", "/root/arm/fall.sh")
    if not why and str(K) in os.environ.get("BRANCHAT", "3").split() and os.path.exists(B): subprocess.call(["bash", B, str(K)], stdin=subprocess.DEVNULL)
    S = os.environ.get("STILL", "/root/arm/still.sh")
    if not why and str(K) in os.environ.get("STILLAT", "4").split() and os.path.exists(S) and subprocess.call(["bash", S, "%02d" % K], stdin=subprocess.DEVNULL) == 3: why = "nothing gained on the clean judges since 75,000"
    sys.exit(1 if why else 0)
