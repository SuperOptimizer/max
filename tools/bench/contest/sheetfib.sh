# sheetfib.sh S [NP 16] [UM 7.91]: the fibre judgement (fibstep.py) of the sheets' own ground alone: the strip with every grade 0 that no sheet of 1 cm2 and over holds. /root/S/lay/of-sheets.txt
S=$1; NP=${2:-16}; export UM=${3:-7.91}; cd /root/$S; . /root/env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore; mkdir -p sfib; for e in txt ct.u8 xyz.f4 -slant.npz; do case $e in -*) ln -sfn $PWD/lay/s$e sfib/s$e;; *) ln -sfn $PWD/lay/s.$e sfib/s.$e;; esac; done
nice python3 -W ignore - lay/s umb0.txt sfib/s.g.u8 <<'P'
import os, sys, numpy as np; UM = float(os.environ["UM"])
src = open("/root/pkg/sheetcut.py", encoding="utf8").read().split("def one(q):")[0]; ns = {"__name__": "x"}; exec(compile(src, "sheetcut", "exec"), ns)
O, U, out = sys.argv[1:4]; Q = float(open(O + ".txt").read().split()[4]); mm = Q * 2 * UM / 1000
h, w, _, L, _, keep = ns["cutup"](O, U, 1, mm); k = np.zeros(int(L.max()) + 1, bool); k[keep] = 1; g = np.fromfile(O + ".g.u8", "u1").reshape(h, w); a = (8e-4 * UM) ** 2
old = g.copy(); g[~k[L]] = 0; g.tofile(out); print("ground of the sheets", round((g >= 2).sum() * a, 1), "cm2; trusted", round((g == 3).sum() * a, 1), "; other followed ground", round(((old >= 2) & (g == 0)).sum() * a, 1))
P
AT=0,6,12,18,24,30,36,42 NP=$NP nice python3 -W ignore max/tools/bench/p3/fibstep.py sfib/s lay/sl.npz > sfib/of-sheets.part 2>&1; mv sfib/of-sheets.part lay/of-sheets.txt; grep -E "^(all|trusted|most likely|along|up)|made up|moved" lay/of-sheets.txt; echo "SHEETFIB ENDS"
