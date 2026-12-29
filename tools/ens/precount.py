"""precount.py WINDOWS.tsv SHAPES.json LABDIR ATLAS.lst: big.py's counts of known voxels ahead of time, into $KNOWN: ATLAS's windows, then every own set's as soon as its volume is whole (ens-SET.SCAN.txt). Ends when all are counted or $KNOWN.stop is there"""
import os, re, sys, time
from multiprocessing import Pool
W, LAB, ATL = sys.argv[1], sys.argv[3], sys.argv[4]; sys.argv = ["big.py", W, sys.argv[2], LAB, ATL, "-", "-", "-"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import big
if __name__ == "__main__":
    X = {}
    for l in open(W).read().split("\n")[:-1]: f = l.split("\t"); X.setdefault(f[0] + "." + re.search(r"20\d{12}", f[1])[0], []).append(l)
    with Pool(int(os.environ.get("JOBS", "8"))) as e:
        t = time.time(); big.cached(e, big.known, [l for l in open(ATL).read().split("\n") if l.strip()]); print("ATLAS %.0f s" % (time.time() - t), flush=True)
        while X and not os.path.exists(os.environ["KNOWN"] + ".stop"):
            for k in [k for k in X if os.path.exists(f"{LAB}/{k}.txt")]: t = time.time(); big.cached(e, big.own1, X[k]); print(k, len(X.pop(k)), "windows, %.0f s" % (time.time() - t), flush=True)
            time.sleep(5)
    print("PRECOUNTDONE")
