# gridvote.sh DIR UMB.txt UW PYTHON: gridprep.py's boxes DIR/k0 .. k7 voted from one, two, three and four shifted grids, each box alone, and judged together (docs/wsm.md, "How many grids?"); from the directory that max lies in
G=$1; U=$2; UW=$3; PY=$4; export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=${T:-6} PYTHONWARNINGS=ignore; ARMS="0 1 2 3 01 23 012 0123"
for i in 0 1 2 3 4 5 6 7; do set -- $(head -1 $G/k$i/box.txt); d=$G/k$i
 for a in $ARMS; do [ -e $d/f-g$a.npz ] && continue; L=""; for p in $(echo $a | sed 's/./& /g'); do L="$L $d/p$p,192,1,-192,-192,-192"; done; mkdir -p $d/v
  $UW vote $d/v/v $(($2-$1)) $(($4-$3)) $(($6-$5)) $L --org $1,$3,$5 --umb $U --sense -1 --vote 0 --lam .1 > $d/v/$a.log 2>&1 || { echo "vote $i $a failed"; tail -2 $d/v/$a.log; exit 1; }
  $PY -c "
import numpy as np
h=($(($2-$1))//2,$(($4-$3))//2,$(($6-$5))//2); m=lambda e,t: np.fromfile('$d/v/v.'+e,t).reshape(h); np.savez_compressed('$d/f-g$a.npz',num=m('num.i16','i2'),phi=m('phi.i8','i1'),coh=m('coh.u8','u1'))"; done; echo "box $i voted $(date +%T)"; done
B=$(echo $G/k0,$G/k1,$G/k2,$G/k3,$G/k4,$G/k5,$G/k6,$G/k7); $PY max/tools/bench/armjudge.py $B g0123 g0 g1 g2 g3 g01 g23 g012; echo GRIDS DONE
