# laychain.sh S:LO ..: lower parts laid one after the other as soon as each is set (set5.sh): old count, figures, the slip test, the held counts beside the next laying
cd /root; . /root/env.sh; t() { echo "$(date -u +%T) $*"; }
for a in "$@"; do S=${a%%:*}; LO=${a#*:}; until grep -q "SET $S DONE" logs/set5-$S.log 2> /dev/null; do sleep 3; done; t "lay $S begins"; mkdir -p $S/logs; PAR=8 bash pkg/lay.sh $S lay Jw $(seq $LO 0) > $S/logs/layall.log 2>&1; tail -n 1 $S/logs/layall.log | grep -q "LAY DONE" || { t "$S LAYING FAILED: $(tail -n 2 $S/logs/layall.log | cut -c1-200)"; continue; }
 t "$S laid: $(grep -h "^GATE" $S/lay/gate.txt)"; (cd $S; NP=8 nice python3 -W ignore /root/pkg/flatslip.py Jw $LO 0 lay/u.n lay/slip > lay/flat.txt 2>&1; cat lay/flat.txt | cut -c1-900)
 Z=$(awk -v a=$LO '$1 >= a && $1 <= 0 {s += $2; n++} END {print int(s / n / 2) * 2}' $S/slabs.txt); bash fin1.sh $S lay $Z Jw > logs/fin-$S.log 2>&1; t "$S FIGURES DONE at $Z"
 (cd /root/$S; mkdir -p h; UM=$(python3 -c "import json; print(json.load(open('/root/pkg/$S.json')).get('um', 9.362))"); export UM; UW_THREADS=12 nice -n 10 bash /root/pkg/held.sh Jw lay/u h/h $LO 0 > logs/held.log 2>&1; NP=12 nice -n 10 python3 -W ignore /root/pkg/held.py Jw lay/u.n lay/s lay/s h/h-a h/h-b h/h-c > logs/heldlay.log 2>&1; echo "$(date -u +%T) $S HELD DONE") &
done; wait; t "LAYCHAIN DONE"
