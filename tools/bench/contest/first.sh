# first.sh SCROLL K0 SEED: a scroll's first slab: tiles by whole9.py beside this (go.sh), the judge's boxes, one grid with both senses, then four grids; docs/wsm.md, "The smallest contest scrolls"
S=$1; K=$2; SEED=$3; cd /root/$S; exec 8> logs/first$K.lock; flock -n 8 || { echo 'another first.sh of this slab runs'; exit 1; }; . /root/env.sh; export PYTHONWARNINGS=ignore OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; P=max/tools/bench/p3; T=boxes/t; mkdir -p $T; set -- $(awk -v k=$K '$1==k {print $2,$3,$4,$5,$6}' slabs.txt); z=$1 y=$2 ny=$3 x=$4 nx=$5; N="704 $ny $nx"; G="$z $y $x $N"; t() { echo "== $(date -u +%H:%M:%S) $*"; }
until [ "$(cat w/ct.k 2>/dev/null)" = $K ]; do sleep 2; done; t scan
[ -e ct.u8 ] || { head -c $((704 * ny * nx)) /dev/shm/ct.u8 > ct.part && mv ct.part ct.u8; }
[ -e $T/n.uwn ] || { python3 tozarr.py ct.u8 $N ct.zarr && bin/uw norms ct.zarr $T/n.tmp 0 704 > logs/norms.log 2>&1 && mv $T/n.tmp $T/n.uwn; rm -r -- ct.zarr; }; t "norms $(tail -1 logs/norms.log | cut -c1-100)"
vote() { o=$1; s=$2; shift 2; a=; for p in "$@"; do a="$a $T/n$p,192,1,-192,-192,-192"; done; [ -e $T/$o.n ] || nice bin/uw vote $T/$o $N $a --org $z,$y,$x --umb umb0.txt --sense $s --vote 0 --lam .1 --sect 128,32,8 --all 0 --keep 1 > logs/v-$o.log 2>&1; t "vote $o rc $?"; tail -3 logs/v-$o.log | cut -c1-240; }
J="python3 $P/slabjudge.py $T ct.u8 $T/n.uwn $(echo $N | tr ' ' ,) $z,$y,$x umb0.txt"; B=$(echo $T/k{0..7} | tr ' ' ,)
judge() { n=$1; s=$2; UMB=umb0.txt SENSE=$s python3 $P/slabcut.py $T/$n $T/$n.num.i16 $T $n $G $T/$n.n $T/$n.g; for i in 0 1 2 3 4 5 6 7; do python3 -c "
import sys; sys.path.insert(0,'max/tools/bench'); from votemark import faults
faults('$T/k$i','$n')" & done; wait; }
until [ -e w/T/$K/0/L34/org.txt ]; do sleep 3; done; python3 jprep.py $K 0
[ -e $T/k7/box.txt ] || $J cut $z,$((z + 704)) $SEED g0
vote m1 -1 0 & vote p1 1 0 & wait; for a in "m1 -1" "p1 1"; do judge $a; done; python3 max/tools/bench/armjudge.py $B m1 p1 | sed -n '/together/,$p'; python3 max/tools/bench/markl.py read cut1e-9.npz m1 m1 $T/k{0..7} | tail -1; python3 max/tools/bench/markl.py read cut1e-9.npz p1 p1 $T/k{0..7} | tail -1; t "one grid read: write w/sense"
until [ -s w/sense ]; do sleep 3; done; s=$(cat w/sense); until [ -e home/$K.here ]; do sleep 5; done; [ $s = -1 ] && o=m1 || o=p1
t "FIRST GRID DONE"
# the four grids are read from the packed vote (readpack.sh): whole9.py takes a slab's middle tiles away as soon as its vote is packed, and a vote made here from what was left read 4.2 faults a cm on PHerc0826 (void)
exec bash /root/pkg/readpack.sh $S $K v4 $o
