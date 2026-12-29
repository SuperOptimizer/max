#!/bin/bash
# plans.sh: (on the machine, beside the long run) keeps it fed without anybody awake. New plans (replan.sh): the first at FIRST or once all N own label volumes are whole; again when the last of them is, or no builder works any more and new ones are there, or MOREP3 more of Paris 3's boxes came, never sooner than two parts after the one before, nor in the last quarter.
# roll.sh is begun again if it has ended before its time (a failed plan too). The machine's hard stop (/root/deadline) stays 3 hours past the run's reckoned end, moves only forward, only while the trainer gets on, and never past LAST. plan.last: volumes, boxes and part of the last plan.
cd /root/ph2; B=/root/ph2/big; M=/root/maxd; N=${N:-20} FIRST=${FIRST:-0} MOREP3=${MOREP3:-25} LAST=${LAST:?epoch that the hard stop never passes}; say() { echo "$(date -u +%H:%M:%S) $*"; }; fails=0; rolls=0; quiet=0; old=0
vols() { ls /root/lab/big/ens-*.txt 2>/dev/null | wc -l; }; boxes() { wc -l < p3/got.tsv 2>/dev/null || echo 0; }; up() { ps -eo args | awk -v s="$1" '$1=="bash" && $2 ~ ("(^|/)" s "$")' | grep -q .; }
while :; do
  grep -qE "BIGDONE|BIGSTOP" $B/bigrun.log && { say "PLANSDONE the run has ended: $(tail -1 $B/bigrun.log | cut -c1-150)"; exit; }
  now=$(cat $B/now) P=$(ls $B/big-[0-9][0-9].lst | wc -l) t=$(date +%s); step=$(tail -1 $B/run/train.tsv | cut -f1)
  # the hard stop: windows to go at .95 s, 10 minutes a look, 3 hours
  W=$(cat $B/big-[0-9][0-9].lst | wc -l); g=$((9000+W-step)); e=$((t+g*95/100+(P-now)*600+10800)); [ $e -gt $LAST ] && e=$LAST
  if [ "$step" != "$old" ]; then old=$step; d=$(cat /root/deadline); [ $e -gt $((d+60)) ] && { echo $e > /root/deadline; [ $((e-d)) -gt 1200 ] && say "hard stop now $(date -u -d @$e '+%d %b %H:%M') UTC, $g steps to go"; }; fi
  if ! up replan.sh; then
    ps -eo args | grep -qE "[l]ab(q)?.sh " && quiet=0 || quiet=$((quiet+1)); v=$(vols) q=$(boxes); read lv lq lp 2>/dev/null < plan.last || { lv=0 lq=0 lp=-9; }; go=
    if [ $((P-now)) -ge 4 ] && [ $((now*4)) -lt $((P*3)) ] && [ $now -ge $((lp+2)) ]; then   # (never once the rate falls)
      if [ $lp = -9 ]; then { [ $t -ge $FIRST ] || [ $v -ge $N ]; } && go=first; else [ $v -gt $lv ] && { [ $v -ge $N ] || [ $quiet -ge 10 ]; } && go="$v volumes"; [ $q -ge $((lq+MOREP3)) ] && go="$go $q boxes"; fi; fi
    if [ -n "$go" ] && [ $fails -lt 3 ]; then say "new plan: $go"; bash $M/tools/ens/replan.sh 0 >> replan.log 2>&1; if tail -1 replan.log | grep -q REPLANDONE; then echo "$v $q $now" > plan.last; fails=0; else fails=$((fails+1)); say "PLANFAILED $(tail -1 replan.log | cut -c1-200)"; fi; continue; fi
    if ! up roll.sh; then for f in $B/big-[0-9][0-9].lst; do k=${f%.lst}; [ $((10#${k: -2})) -ge $now ] && [ ! -e $k.ok ] && { [ $rolls -lt 8 ] || break; rolls=$((rolls+1)); say "roll.sh once more"; cp $M/tools/ens/roll.sh roll.sh; KEEPL="/root/ph2/run/val.lst /root/ph2/run/hand.lst /root/ph2/run/gr/fine.lst" setsid nohup nice bash roll.sh $B $P 2 >> $B/roll.log 2>&1 < /dev/null & break; }; done; fi
  fi; sleep 30
done
