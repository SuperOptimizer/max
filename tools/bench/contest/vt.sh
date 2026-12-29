# vt.sh DZ,DY,DX: PHerc0358's test slab from its vctomo volume (which lies DZ,DY,DX further) against the older one, one grid each of the same places, judged on both scans' boxes; docs/unroll.md
cd /root/0358; exec 6> logs/vt.lock; flock -n 6 || exit 1; . /root/env.sh; export PYTHONWARNINGS=ignore OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; IFS=, read dz dy dx <<< "$1"; P=max/tools/bench/p3; T=boxes/t; V=boxes/v; mkdir -p $V; z=4194 y=990 ny=5728 x=870 nx=5440; N="704 $ny $nx"; t() { echo "== $(date -u +%H:%M:%S) $*, free $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) GB, disk $(df -m /root | awk 'END {print int($4 / 1024)}')"; }
[ -e $V/ct.u8 ] || { python3 - $dz $dy $dx <<'P' || exit 1
import sys; sys.path.insert(0, "pkg"); sys.argv, d = sys.argv[:1], [int(v) for v in sys.argv[1:4]]; import placev as W
from concurrent.futures import ThreadPoolExecutor
o = [4194 + d[0], 990 + d[1], 870 + d[2]]; n = [704, 5728, 5440]; Q = 1024; assert o[0] + n[0] < 9216
K = [f"c/{a}/{b}/{c}" for a in range(o[0] // Q, (o[0] + n[0] - 1) // Q + 1) for b in range(o[1] // Q, (o[1] + n[1] - 1) // Q + 1) for c in range(o[2] // Q, (o[2] + n[2] - 1) // Q + 1)]
W.fetch(K)
P
bin/vcbox /root/0358v/z2/ $((z + dz)) $((y + dy)) $((x + dx)) $N $V/ct.part 24 && mv $V/ct.part $V/ct.u8; }; t scan
[ -e $V/gv.done ] || { bin/wsm tiles w.pt.zst $V/ct.u8 $N $V/gv --overlap 38 --shift 0,0,0 --org $z,$y,$x --where mask.bin --batch 8 > logs/vt-tiles.log 2>&1 && touch $V/gv.done || { tail -n 3 logs/vt-tiles.log; exit 1; }; }; t "tiles: $(grep '^wsm tiles:' logs/vt-tiles.log | cut -c1-160)"; wc -l $T/g0/tiles.tsv $V/gv/tiles.tsv
[ -e $V/n.uwn ] || { python3 tozarr.py $V/ct.u8 $N $V/ct.zarr && nice bin/uw norms $V/ct.zarr $V/n.tmp 0 704 > logs/vt-norms.log 2>&1 && mv $V/n.tmp $V/n.uwn; rm -r -- $V/ct.zarr; }; t norms
slot() { while pgrep -f "uw vote /dev/shm/v" > /dev/null || pgrep -f "uw vote boxes/n/" > /dev/null || [ $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) -lt 45 ]; do sleep 3; done; }
for a in "o1 $T/g0" "v1 $V/gv"; do set -- $a; [ -e $T/$1.n ] || { slot; nice bin/uw vote $T/$1 $N $2,192,1,0,0,0 --org $z,$y,$x --umb umb0.txt --sense -1 --vote 0 --lam .1 --sect 128,32,8 --all 0 --keep 1 > logs/v-$1.log 2>&1; }; t "vote $1 $(tail -n 1 logs/v-$1.log | cut -c1-160)"; done
[ -e $V/k7/fit-t5.u8 ] || python3 pkg/cutv.py $V/ct.u8 $V/n.uwn $(echo $N | tr ' ' ,) $z,$y,$x $T $V $V/gv; t boxes
for D in $T $V; do for a in o1 v1; do UMB=umb0.txt SENSE=-1 python3 $P/slabcut.py $T/$a $T/$a.num.i16 $D $a $z $y $x $N $T/$a.n $T/$a.g; for i in 0 1 2 3 4 5 6 7; do python3 -c "
import sys; sys.path.insert(0,'max/tools/bench'); from votemark import faults
faults('$D/k$i','$a')" & done; wait; done; echo "judged on the boxes of the $([ $D = $T ] && echo older scan || echo vctomo scan)"; python3 pkg/trust2.py $D o1 v1; python3 max/tools/bench/armjudge.py $(echo $D/k{0..7} | tr ' ' ,) o1 v1 | sed -n '/together/,$p'; python3 max/tools/bench/follow.py $(echo $D/k{0..7} | tr ' ' ,) o1 v1; done
for a in o1 v1; do for st in 3.6 1.8 .9; do echo "ATLAS $a, steps $st mm: $(python3 pkg/atlasjudge.py pkg/0358-atlas.npz $T/$a $(echo $N | tr ' ' ,) $z,$y,$x umb0.txt -1 $st | head -1)"; done; done; t "VT DONE"
