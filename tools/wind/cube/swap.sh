# swap.sh NET ..: does the 2.4 um view reach the net? The judge at 2.4 um read once more with each box shown ANOTHER box's view (the next one of its scroll): what changes by that, beside what the picture itself makes
cd /root/spot/job; J=$PWD; . dn/env.sh; export NWC_TUNE=0 NWC_SEARCH=0 NWC_MCC=$J/mcc/mcc NWC_CACHE=$J/cache OPENBLAS_NUM_THREADS=1; unset NWC_PREC_SET; echo 1000 > /proc/self/oom_score_adj
mkdir -p J24s/fine; for f in ways24.npz win.npz at box.lst v3.npy; do ln -sf $J/J24/$f J24s/$f; done
python3 - <<P
import os
J = "/root/spot/job/"; F = sorted(os.listdir(J + "J24/fine")); S = {}
for f in F: S.setdefault(f.split("_")[0], []).append(f)
for s, L in S.items():
    for a, b in zip(L, L[1:] + L[:1]):
        t = J + "J24s/fine/" + a
        if not os.path.lexists(t): os.symlink(J + "J24/fine/" + b, t)
P
for n in $*; do python3 fib24/read24.py read J24s /root/build/c26/out/cube early/$n/net.nwc $n --real 1 --forbidden $J/v/max/data/forbidden.tsv --threads 6 2>&1 | tail -1 | cut -c1-200
[ -e J24/$n-own.npy ] || python3 fib24/read24.py read J24 /root/build/c26/out/cube early/$n/net.nwc $n-own --own --real 1 --forbidden $J/v/max/data/forbidden.tsv --threads 6 2>&1 | tail -1 | cut -c1-200
python3 - $n <<P
import sys, numpy as np
n = sys.argv[1]; a, o, s = (np.load(p) for p in (f"J24/{n}.npy", f"J24/{n}-own.npy", f"J24s/{n}.npy")); k = np.isfinite(a).all(1) & np.isfinite(o).all(1) & np.isfinite(s).all(1); a, o, s = a[k], o[k], s[k]; r = lambda d: float(np.sqrt((d ** 2).mean()))
for nm, i in (("along the traces", [0, 1]), ("across the sheet", [2])): print(f"{n} {nm}: the reading itself {r(a[:, i]):.3f} turns; real view against the enlarged picture {r(a[:, i] - o[:, i]):.3f}; against another place's view {r(a[:, i] - s[:, i]):.3f}")
P
done
