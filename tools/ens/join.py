"""join.py DIR FROM NEW.lst N BOXES [SEED]: a papyrus that is ready late joins the long run (big.py's DIR/big-NN.lst): N windows of NEW.lst, drawn by lot, take the places of N others in the parts from FROM on, the same number in each part, so that parts and steps stay as they are.
Who gives way is drawn by lot among all windows with the teachers' labels (hand labels and Paris 4's stay), which takes from every papyrus by its share; what gave way goes to DIR/out.lst, for the second pass. A part that trains already, or the one after it (its scans are asked for), is refused.
Windows within 2.5 mm of a held-out box, or without a known face (1,500 voxels), do not come in"""
import sys, os, glob, collections, numpy as np
D, F, NEW, N, BOX = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]; SD = int((sys.argv[6:] + ["1"])[0]); sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)) + "/../ph2", os.path.dirname(os.path.abspath(__file__))]
import near, known as K
from multiprocessing import Pool
if __name__ == "__main__":
    now = int(open(D + "/now").read()) if os.path.exists(D + "/now") else -1; P = sorted(glob.glob(D + "/big-[0-9][0-9].lst"))[F:]
    if F < now + 2 or not P: raise SystemExit(f"part {now} trains: a papyrus can join from {now + 2} on")
    L = near.rd(NEW); B = near.boxes(BOX); r = np.random.default_rng(SD); old = set(l for f in glob.glob(D + "/big-[0-9][0-9].lst") for l in near.rd(f)); L = [L[i] for i in r.permutation(len(L)) if L[i] not in old and not near.near(L[i], B)]
    with Pool(8) as e: L = [l for l, k in zip(L, e.imap(K.known, L, chunksize=16)) if k >= 1500][:N]
    n = np.diff(np.linspace(0, len(L), len(P) + 1).astype(int)); i = 0; out = []
    for f, m in zip(P, n):
        X = near.rd(f); g = [j for j, l in enumerate(X) if "/ens-" in l.split()[7] or "/atlas-" in l.split()[7]]
        for j in r.choice(g, m, replace=False): out.append(X[j]); X[j] = L[i]; i += 1
        open(f + ".t", "w").write("\n".join(X) + "\n"); os.replace(f + ".t", f)
        if os.path.exists(f[:-4] + ".ok"): os.remove(f[:-4] + ".ok")
    open(D + "/out.lst", "a").write("".join(l + "\n" for l in out)); q = collections.Counter(l.split()[7].split("/")[-1] for l in out); print(i, "windows joined parts", F, "to", F + len(P) - 1, "; gave way:", dict(q.most_common(8)))
