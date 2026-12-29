#!/bin/bash
# sq.sh NAME CT/LEVEL [args of squares.py make after OUT] (in /root/lab): the squares placed, checked, moved by the shifts found, checked again, their faces
. /root/env.sh; export PYTHONPATH=/root/lp MAX_BOX=/root/lab/out/box OMP_NUM_THREADS=1; N=$1; CT=$2; shift 2; P="nice -n 10 python3 -W ignore"
[ -d $N ] || $P tools/teach/squares.py make $N "$@" > $N.log 2>&1
ck(){ ls -d $1/* | xargs -P 8 -n 4 $P tools/teach/squares.py check $CT 2>/dev/null | sort > $2; }
ck $N $N-ck.txt; S=""; A=("$@"); [ "${A[-1]}" = --reg ] && { S=--reg; unset "A[-1]"; }
$P tools/teach/squares.py make $N-m "${A[@]}" $N-ck.txt $S > $N-m.log 2>&1; ck $N-m $N-ck2.txt
$P tools/stripseg.py $CT z$N $(ls -d $N-m/*) > $N-faces.txt 2>&1; echo SQ $N $(ls $N | wc -l) $(ls $N-m | wc -l) $(ls z$N | wc -l)
