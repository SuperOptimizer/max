# readpack.sh SCROLL K NAME BASEARM: the packed vote of slab K (whole9.py: four grids, all tiles) solved and read in the judge's boxes: the mark's three lines; docs/wsm.md, "The smallest contest scrolls"
S=$1; K=$2; n=$3; b=$4; cd /root/$S; exec 9> logs/readpack$K.lock; flock -n 9 || { echo 'another reading of this slab runs'; exit 1; }; rm -f -- boxes/t/k?-m/faults-$n.npz;   # two at once read a half-painted field: PHerc0358's first four-grid reading (.55 faults a cm) was void
 . /root/env.sh; export PYTHONWARNINGS=ignore OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; P=max/tools/bench/p3; T=boxes/t; set -- $(awk -v k=$K '$1==k {print $2,$3,$4,$5,$6}' slabs.txt); z=$1 y=$2 ny=$3 x=$4 nx=$5; N="744 $ny $nx"; s=$(cat w/sense); t() { echo "== $(date -u +%H:%M:%S) $*"; }
grep "slab $K: vote of" logs/whole9.log; [ -e $T/$n.lab.u8 ] || python3 $P/compact.py unpack home $K $N $T/$n; ls -la $T/$n.*
[ -e $T/$n.n ] || { nice bin/uwk solve $T/$n.g $T/$n.part --slot $T/$n.s --sect 128,32,8 --all 0 | tail -2 && mv $T/$n.part $T/$n.n; }; t solved; [ -e $T/$n.num.i16 ] || python3 $P/repaint.py $T/$n $T/$n.n $T/$n $N; t painted
UMB=umb0.txt SENSE=$s python3 $P/slabcut.py $T/$n $T/$n.num.i16 $T $n $z $y $x $N $T/$n.n $T/$n.g; for i in 0 1 2 3 4 5 6 7; do python3 -c "
import sys; sys.path.insert(0,'max/tools/bench'); from votemark import faults
faults('$T/k$i','$n')" & done; wait; B=$(echo $T/k{0..7} | tr ' ' ,)
python3 max/tools/bench/armjudge.py $B $b $n ; python3 max/tools/bench/follow.py $B $b $n; python3 max/tools/bench/markl.py read cut1e-9.npz $n $n $T/k{0..7} | grep "trusted"
for a in "$n 744" "$b 704"; do set -- $a; [ -e pkg/$S-atlas.npz ] && for st in 3.6 1.8 .9; do echo "ATLAS $1, steps $st mm:"; python3 pkg/atlasjudge.py pkg/$S-atlas.npz $T/$1 $2,$ny,$nx $z,$y,$x umb0.txt $s $st | head -1; done; done; t "READ DONE"
