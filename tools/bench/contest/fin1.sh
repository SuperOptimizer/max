# fin1.sh SCROLL B Z: after LAY DONE: closing figures, section with turns, the class "sure" (read, then marked), the list of gaps
S=$1; B=$2; Z=$3; cd /root; . env.sh; while pgrep -f "[f]romvotes.sh $S " > /dev/null; do sleep 5; done; until grep -q "LAY DONE" /root/$S/logs/layall.log; do sleep 5; done; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export UM=$(python3 -c "import json; print(json.load(open('/root/pkg/$S.json')).get('um', 9.362))") SCAN="$S $(grep -o "20[0-9]\{12\}" /root/pkg/$S.json | head -1)"; X=${4:-Jw}
grep -q "FIGS DONE" /root/$S/$B/figs.txt 2> /dev/null || bash pkg/figs.sh $S $B $Z; cd /root/$S; P="nice python3 -W ignore"
[ $UM = 9.362 ] || [ -e $B/s.g0.u8 ] || { $P /root/pkg/likely.py $B/s $B/sl.npz $X $B/u.n $B/lk > /dev/null; $P /root/pkg/quirks.py $B/s $B/sl.npz $X $B/u.n | grep -v "other side" > $B/quirks.txt; }
$P /root/pkg/secstrip.py $B/s lay/raw3 $Z $B/sec-turns.jpg --turns $B/sl.npz 5 > $B/fin.txt 2>&1
[ -e $B/s.g0.u8 ] || { $P /root/pkg/likely.py read $B/lk $B/s -99 99 >> $B/fin.txt 2>&1; $P /root/pkg/likely.py mark $B/s $B/lk >> $B/fin.txt 2>&1; }
[ -e $B/s.air.u8 ] || $P /root/pkg/airdown.py $B/s $(( $(env -u OMP_NUM_THREADS nproc) * 3 / 4 )) > $B/air.txt 2>&1   # ground where the scan shows nothing: marked, and bridged if it had been followed
[ -e $B/s.wall.u8 ] || $P /root/pkg/wall.py $B/s umb0.txt > $B/wall.txt 2>&1   # and where it lies on the scan's own wall
[ -e $B/realgaps-all.json.zst ] || { $P /root/pkg/realgaps.py $B/s $B/sl.npz umb0.txt $B/realgaps-all.json 0 $B/thin.npz >> $B/fin.txt 2>&1; zstd -q -f -9 $B/realgaps-all.json; }; echo FIN1 DONE >> $B/fin.txt
