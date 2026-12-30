# par.sh S LO HI [ahead]: the held counts beside the closing figures instead of after them; with ahead they are counted here, while the scan is fetched after the first pass; else their files come from another machine (h/there)
S=$1; LO=$2; HI=$3; cd /root/$S; . /root/env.sh; t() { echo "$(date -u +%T) $S $*"; }; mkdir -p h
[ "$4" = ahead ] && { until grep -q "^== .* fetch" logs/layall.log; do sleep 5; done; t "held counts begin"; UW_THREADS=12 nice -n 19 bash /root/pkg/held.sh Jw lay/u h/h $LO $HI > logs/held.log 2>&1; touch h/there; t "held counts there"; }
until [ -e h/there ] && tail -n 3 logs/layall.log | grep -q "LAY DONE"; do tail -n 1 logs/layall.log | grep -q "FAILED" && { t "NOT LAID"; exit 1; }; sleep 3; done
[ -e lay/s.held.u8 ] && { t "held there already"; exit; }; t "held on the strip"; NP=16 nice -n 5 python3 -W ignore /root/pkg/held.py Jw lay/u.n lay/s lay/s h/h-a h/h-b h/h-c > logs/heldlay.log 2>&1; ls -la lay/s.held.u8 | cut -c24-; t "PAR ENDS"
