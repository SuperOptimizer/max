# cmpup.sh: PHerc0211's slab -6 read from our uploaded copy (volcomp q 2; this folder's home/) against the packed lossless copy (/root/0211-test/home): the same eight boxes, trusted share of the papyrus and faults, paired; docs/wsm.md, "Uploads or packed copies"
K=-6; cd /root/0211; . ./env9.sh; export PYTHONWARNINGS=ignore OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; P=max/tools/bench/p3; T=boxes/t; mkdir -p $T; read z y ny x nx <<< $(awk -v k=$K '$1==k {print $2,$3,$4,$5,$6}' slabs.txt); N="704 $ny $nx"; NC=$(echo $N | tr ' ' ,); t() { echo "== $(date -u +%H:%M:%S) $*"; }
until [ -e w/T/$K/0/L34/org.txt ]; do sleep 1; done; [ -e $T/g0/plain ] || { python3 jprep.py $K 0; mkdir -p $T/gu; cp $T/g0/* $T/gu/ && bin/wsm unpack $T/gu > logs/unpack.log 2>&1 && rm -r -- $T/g0 $T/n0 && mv $T/gu $T/g0 && touch $T/g0/plain; tail -n 1 logs/unpack.log; }
until [ "$(cat w/ct.k 2> /dev/null)" = $K ] || [ -e home/$K.here ]; do sleep 2; done   # before that a file of the scan may still be missing, and would be read as 0
[ -e ct.u8 ] || { nice bin/vcbox w/z2/ $z $y $x $N ct.part 16 && mv ct.part ct.u8; }
[ -e $T/n.uwn ] || { python3 tozarr.py ct.u8 $N ct.zarr && nice bin/uw norms ct.zarr $T/n.tmp 0 704 > logs/norms.log 2>&1 && mv $T/n.tmp $T/n.uwn; rm -r -- ct.zarr; }; t "norms"
[ -e $T/k7/box.txt ] || python3 $P/slabjudge.py $T ct.u8 $T/n.uwn $NC $z,$y,$x umb0.txt cut $z,$((z + 704)) 211 g0 | head -3; t boxes
until [ -e home/$K.here ]; do sleep 3; done; s=$(cat w/sense); M="744 $ny $nx"
for a in "vp /root/0211-test/home" "vu home"; do set -- $a; n=$1; h=$2; (python3 $P/compact.py unpack $h $K $M $T/$n > /dev/null; nice bin/uwk solve $T/$n.g $T/$n.part --slot $T/$n.s --sect 128,32,8 --all 0 | tail -1 | cut -c1-200 && mv $T/$n.part $T/$n.n; python3 $P/repaint.py $T/$n $T/$n.n $T/$n $M > /dev/null; UMB=umb0.txt SENSE=$s python3 $P/slabcut.py $T/$n $T/$n.num.i16 $T $n $z $y $x $M $T/$n.n $T/$n.g > /dev/null; for i in 0 1 2 3 4 5 6 7; do python3 -c "
import sys; sys.path.insert(0,'max/tools/bench'); from votemark import faults
faults('$T/k$i','$n')" & done; wait) & done; wait %1 %2 2> /dev/null; wait; t fields
B=$(echo $T/k{0..7} | tr ' ' ,); python3 pkg/trust2.py $T vp vu; python3 max/tools/bench/armjudge.py $B vp vu | sed -n '/together/,$p'; python3 max/tools/bench/follow.py $B vp vu
for n in vp vu; do for st in 3.6 1.8; do echo "ATLAS $n, $st mm: $(python3 pkg/atlasjudge.py pkg/0211-atlas.npz $T/$n 744,$ny,$nx $z,$y,$x umb0.txt $s $st 2>&1 | head -n 1)"; done; done; for h in /root/0211-test/home home; do du -sm $h; done; t "CMPUP DONE"
