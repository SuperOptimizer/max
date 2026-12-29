# lay.sh SCROLL DIR J K ..: packed slabs K .. (upwards, joined) laid as one strip: digests, solves alone, blocks of three, units, laid twice (the second time held by the fibres), map, bridges, levels, scan, marks, picture, packed map: Paris 3's four.sh for another scroll
S=$1; B=$2; X=$3; shift 3; cd /root/$S; . /root/env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; M=max/tools/bench/p3; P="nice python3 -W ignore"; mkdir -p $B $X; U=$(python3 -c "import json; print(json.load(open('/root/pkg/$S.json'))['raw'])")
export UM=$(python3 -c "import json; print(json.load(open('/root/pkg/$S.json')).get('um', 9.362))")   # um a voxel, for the tools that tell millimetres
LO=$1; for HI in "$@"; do :; done; t() { echo "== $(date -u +%H:%M:%S) $1, disk $(df -m /root | tail -1 | awk '{print $4}') MB"; }
until_() { until [ -e "$1" ]; do [ -e w/STOPL ] && exit; sleep 5; done; }
one() { k=$1; until_ home/$k.here; [ $k = $HI ] || until_ home/$((k + 1)).here; until_ home/$k.grit.npy
 [ -e $X/$k.geo.npz ] || $P $M/sheetgeo.py home $X $k 8; grep -q "ahead" $M/onepiece.py && nohup flock logs/ahead.lock $P $M/onepiece.py ahead $X/$k.geo.npz $U $B/raw3 3 > logs/ahead$k.log 2>&1 &   # one slab at a time: 32 requests, the server allows us 48
 [ -e $X/$k.rel.npy ] || $P $M/sheetrelief.py home $X $k 12; [ -e $X/$k.npz ] || $P $M/joinslabs.py digest home $X $k
 [ -e $X/$k.n ] || { nice bin/uwk solve $X/$k.g $X/$k.part --slot $X/$k.s --sect 128,32,8 --all 0 > logs/alone$k.log && mv $X/$k.part $X/$k.n; }; echo "$(date -u +%H:%M:%S) $k alone: $(tail -1 logs/alone$k.log | cut -c1-140)"; }
[ -e bin/pick.so ] || gcc -std=gnu2x -O3 -march=native -ffast-math -shared -fPIC -pthread -o bin/pick.so $M/pick.c -lm
n=0; for k in "$@"; do one $k & n=$((n + 1)); [ $((n % ${PAR:-6})) = 0 ] && wait; done; wait
t blocks; n=0; for k in "$@"; do ( [ -e $X/$k.mid.npz ] || $P $M/rollpieces.py block bin/uwk $X home $k $LO $HI | tail -1 ) & n=$((n + 1)); [ $((n % ${PAR:-6})) = 0 ] && wait; done; wait
export STEPS=${STEPS:-1500} STEPS2=${STEPS2:-600}   # thirteen slabs: with 110 and 60 steps the first laying of PHerc0358 was left at 4e-4 along and its inner end was drawn torn; it needs some 300 steps in the first round. Three slabs came to 3e-5 with them
# COUNT=2: count2.sh, the count of 28 December, not the default before it is laid better than the old one (docs/unroll.md)
t units; [ -e $B/u.n ] || { [ "${COUNT:-1}" = 2 ] && bash pkg/count2.sh $X $B "$@"; } || [ "${COUNT:-1}" = 2 ] || { W="env UW=$(ls /root/wide/uw-wide-v3 2> /dev/null || echo "$UW") UW_THREADS=8 $P $M/units.py $X"   # three times: with the cubes shifted by half and parted where the first count stepped, slips along the cubes' faces close (PHerc0211: 5 % of the area)
 $W $B/u1 "$@"; SPLIT=$B/u1.n SHIFT=128 $W $B/u2 "$@"; SPLIT=$B/u2.n $W $B/u "$@"; } | grep "votes between\|in vain\|weight missed" | grep -v "  unit"
[ -e $B/u.n ] || { echo "COUNT FAILED"; exit 1; }
$P pkg/facegate.py $X $LO $HI $B/u.n $B/faces.tsv $B/tiles.tsv > $B/gate.txt 2>&1; cat $B/gate.txt   # does the count slip at the cubes' faces? publish.py asks for it
NP=8 $P pkg/flatslip.py $X $LO $HI $B/u.n $B/slip > $B/flat.txt 2>&1; cat $B/flat.txt   # and anywhere else along a flat plane? facegate.py is blind to the shifted cubes' faces; $B/slip-flat.tsv goes out with the strip (INFO "flat")
LS=$M/laysheet.py; for r in 1 2; do   # LAYSHEET2: another program for the second laying
 if [ $r = 1 ]; then o=$B/a; unset FIB; export EV=3e-5; [ -e $B/dirs.done ] && [ $(ls $X/*.fib.npy 2> /dev/null | wc -l) -ge $# ] && continue; else o=$B/s; export FIB=$X EV=3e-6 GW=${GW:-100}; LS=${LAYSHEET2:-$LS}; fi   # GW: the holds between parts; at 1 the hold by height outpulled them, and PHerc0358's strip jumped by up to 3 cm at its joints
 t "lay $r"; [ -e ${o}l.npz ] || { NT=40 $P $LS $X home $B/u.n $o "$@" && $P $M/leaves.py $o.npz $X ${o}l.npz && rm $o.npz && { [ $r = 1 ] || [ -n "$NOPICK" ] || { $P $M/pick.py ${o}l.npz $X ${o}p.npz && mv ${o}p.npz ${o}l.npz && mv ${o}p.txt $B/pick.txt; }; }; }   # pick.py: one sheet a turn, chosen along the sheet (docs/wsm.md, "The saw")
 [ $r = 2 ] && [ -n "$OLDMAP" ] && { export GRID=$OLDMAP.txt; [ -e $B/regrid.txt ] || { NP=30 $P $M/surfmap.py map ${o}l.npz $X $o 4; $P $M/regrid.py $OLDMAP $o ${o}l.npz ${o}q.npz > $B/regrid.part && mv ${o}q.npz ${o}l.npz && mv $B/regrid.part $B/regrid.txt && cat $B/regrid.txt; }; }   # OLDMAP: the published map this strip is laid anew from (its .txt, .xyz.npy, .g.npy): rows and columns stay
 NP=30 $P $M/surfmap.py map ${o}l.npz $X $o 4; [ $r = 1 ] || { t bridge; $P $M/bridge.py $o ${o}l.npz 30; t levels; $P $M/levels.py $o ${o}l.npz $X umb0.txt 10 24 | tail -2; }
 t fetch; $P $M/onepiece.py fetch $o $U $B/raw3 3; $P $M/surfmap.py scan $o $B/raw3 3 30; $P $M/gritmask.py $o home "$@"; $P $M/fibreslant.py $o 30 | tail -1
 [ $r = 1 ] && { $P $M/laysheet.py dirs ${o}l.npz $o $X && touch $B/dirs.done; rm -f -- $o.xyz.f4 $o.two.u8 $o.ct.u8 $o.g.u8 $o.grit.u8 ${o}l.npz; }
done
t marks; NP=30 $P $M/selfcross.py $B/s $B/sl.npz all | tail -1; $P $M/gapkind.py $B/s $B/sl.npz $X umb0.txt 24; $P $M/striprows.py $B/s $B/s.png; $P $M/fibstep.py $B/s $B/sl.npz > $B/fibstep.txt 2>&1; tail -8 $B/fibstep.txt; t signs; $P pkg/likely.py $B/s $B/sl.npz $X $B/u.n $B/lk | tail -1; $P pkg/quirks.py $B/s $B/sl.npz $X $B/u.n | grep -v "other side" > $B/quirks.txt; cat $B/quirks.txt; t pack; $P $M/mappack.py pack $B/s $B/s.map 16; t end; [ -s $B/s.map ] && [ -s $B/fibstep.txt ] && echo LAY DONE || { echo "LAYING FAILED: no map"; exit 1; }
