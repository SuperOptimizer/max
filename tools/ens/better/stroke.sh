#!/bin/bash
# stroke.sh NET ..: strokejudge.py on the columns (two parts) and the letters, all paired with the first net; pictures in res/
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
R=$HM/ink/better/res; P=$HOME/wsm/venv/Scripts/python.exe; T=$HOME/max-wt/inkbetter/tools/ens/strokejudge.py; export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
for q in ${Q:-cols:0:37.45 cols:1:37.45 ann:0:34.56}; do IFS=: read f j um <<< $q; A=; for n in "$@"; do [ -f $R/$n/pts-$f.npz ] && A="$A $n=$R/$n/pts-$f.npz@nowF_$j"; done; env ${PAIR:+PAIR=$PAIR} $P $T pic $f$j $R/$1/pts-$f.npz tea_$j $um $A; done
