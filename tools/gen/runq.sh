#!/bin/bash
# runq.sh QUEUE [ID]: (on the bench's machine, in /root) the arms of QUEUE in turn, a line each: ARM FOLDS SEED ARGS.. (FOLDS: 0,1,2 or a list's name for a run of its own, lists/tr-NAME.tsv; MIX/0,1,2: from lists/MIX). A fold done (runs/ARM-fF/done) is not run again; lines added while it runs are taken up;
# several runners share a queue (a fold is claimed by mkdir). runs/ARM-fF.log, runq.log
cd /root; . ./env.sh; mkdir -p keep; Q=$1; ID=${2:-a}
BASE="--net 16,32,64,96,128/1,1,1,1,2/1,1,1,1 --p 128 --steps 5000 --flat 2500 --warmup 200 --lr 1e-3 --workers 10 --aug 1 --degrade degrade9.bin --averages 30,9,3 --eps 1e-15 --val lists/va.tsv --valn 60 --valevery 2500 --valkeep keep/va.bin --seen 1 --save 5000 --cache 24"
while :; do
  did=0
  while read -r a folds seed args; do
    [ -z "$a" ] || [ "${a:0:1}" = "#" ] && continue
    mix=.; case $folds in */*) mix=${folds%%/*}; folds=${folds#*/} ;; esac
    for f in ${folds//,/ }; do
      d=runs/$a-f$f; [ -e $d/done ] && continue; mkdir -p runs; mkdir runs/$a-f$f.claim 2>/dev/null || continue
      t0=$(date +%s); did=1; B="$BASE"
      # an option given twice: the last one counts
      ${BIN:-bin/train4} lists/$mix/tr-$f.tsv $d $B --seed $seed $args > $d.log 2>&1; rc=$?
      echo "$(date +%H:%M) $ID $a f$f rc $rc $(( $(date +%s) - t0 )) s $(tail -1 $d.log | cut -c1-120)" >> runq.log
      if [ $rc = 0 ]; then touch $d/done; else rm -r runs/$a-f$f.claim; mv $d.log $d.failed-$(date +%s).log; sleep 5; [ $(ls $d.failed-* | wc -l) -lt 2 ] || mkdir runs/$a-f$f.claim; fi
      break 2
    done
  done < $Q
  [ -e stop-$ID ] && { echo "$(date +%H:%M) $ID stopped" >> runq.log; exit; }
  [ $did = 1 ] || sleep 15
done
