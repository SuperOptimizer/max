# chainq.sh NAME S:LO:HI[:both] ..: several scrolls on one machine without a card. Of each the slabs are solved as their votes come (fromvotes.sh, NOLAY); it is laid when all are there; one laying at a time, the others' solves rest meanwhile (tree.py)
# both: solved with the other sense of winding too (senseall.sh) and not laid if that one fits better. Log: logs/chain-NAME.log
cd /root; . /root/env.sh; export KEEP=/root/votes; N=$1; shift; t() { echo "$(date -u +%T) $*"; }; A="$*"
for a in $A; do IFS=: read S LO HI B <<< "$a"; pgrep -f "[f]romvotes.sh $S " > /dev/null || (NOLAY=1 NJ=${NJ:-6} nohup setsid bash pkg/fromvotes.sh $S $LO $HI > logs/from$S.log 2>&1 < /dev/null &); sleep 3; [ -n "$B" ] && ! pgrep -f "[s]enseall.sh $S " > /dev/null && ! grep -q "^all:" /root/$S/logs/senseall.txt 2> /dev/null && (nohup setsid bash -c "until [ -s /root/$S/w/sense ]; do sleep 5; done; bash pkg/senseall.sh $S $LO $HI 3" > logs/both$S.log 2>&1 < /dev/null &); done
(s=; while [ ! -e logs/chain-$N.done ]; do now=$(cat logs/laying-$N 2> /dev/null); w=; [ -n "$now" ] && pgrep -f "laysheet.py Jw home" > /dev/null && w=$now
 [ "$w" = "$s" ] || { for a in $A; do S=${a%%:*}; if [ -n "$w" ] && [ $S != "$w" ]; then python3 pkg/tree.py stop $S; else python3 pkg/tree.py cont $S; fi; done; s=$w; }; sleep 3; done; for a in $A; do python3 pkg/tree.py cont ${a%%:*}; done) > logs/chain-$N-turns.log 2>&1 &
rm -f -- logs/chain-$N.done; L=" "; while :; do left=0
 for a in $A; do IFS=: read S LO HI B <<< "$a"; case "$L" in *" $S "*) continue;; esac; left=1; grep -q FAILED logs/from$S.log 2> /dev/null && { t "$S SOLVES FAILED"; L="$L$S "; continue; }
  grep -q "ready for whole3" logs/from$S.log 2> /dev/null || continue
  [ -z "$B" ] || { grep -q "^all:" $S/logs/senseall.txt 2> /dev/null || continue; grep -q "^all: the sense as read" $S/logs/senseall.txt || { t "$S SENSE IN DOUBT: not laid: $(tail -n 1 $S/logs/senseall.txt)"; L="$L$S "; continue; }; tail -n 1 $S/logs/senseall.txt; }
  L="$L$S "; cd /root/$S; : > logs/layall.log; echo $S > /root/logs/laying-$N; t "lay $S begins"; PAR=8 bash pkg/lay.sh $S lay Jw $(seq $LO $HI) >> logs/layall.log 2>&1; : > /root/logs/laying-$N
  tail -n 1 logs/layall.log | grep -q "LAY DONE" || { t "$S LAYING FAILED: $(tail -n 2 logs/layall.log | cut -c1-200)"; cd /root; continue; }
  Z=$(awk -v a=$LO -v b=$HI '$1 >= a && $1 <= b {s += $2; n++} END {print int(s / n / 2) * 2}' slabs.txt); t "$S laid: $(grep -h "^GATE" lay/gate.txt); figures at $Z"; cd /root; bash fin1.sh $S lay $Z Jw > logs/fin-$S.log 2>&1; t "$S FIGURES DONE"; done
 [ $left = 0 ] && break; sleep 5; done; touch logs/chain-$N.done; t "CHAIN $N DONE"
