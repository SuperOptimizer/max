#!/bin/bash
# fromq.sh QUEUE: (on the bench's machine, in /root) trials of the 3D net itself, each a short training on from the same old net (c/armC.nwc: docs/ink-train.md's arm C, which knows five of the bench's scrolls) on those five, scored on all places; a line each: ARM ARGS.. (an option given twice: the last counts).
# runs/ARM.log, runs/ARM/val-*.bin (tools/gen/unit.py), fromq.log
cd /root; . ./env.sh; mkdir -p keep
B="--from c/armC.nwc --p 128 --steps 3000 --flat 1500 --warmup 100 --lr 3e-4 --workers 10 --aug 1 --degrade degrade9.bin --eps 1e-15 --averages 9 --val lists/va.tsv --valn 60 --valevery 3000 --seen 1 --save 3000 --cache 24"
while :; do
  did=0
  while read -r a args; do
    [ -z "$a" ] || [ "${a:0:1}" = "#" ] || [ -e runs/$a/done ] || [ -e runs/$a.bad ] && continue
    t0=$(date +%s); did=1; mrg/out/train lists/fromc/tr-c.tsv runs/$a $B $args < /dev/null > runs/$a.log 2>&1; rc=$?
    [ $rc = 0 ] && touch runs/$a/done || touch runs/$a.bad
    echo "$(date +%H:%M) $a rc $rc $(( $(date +%s) - t0 )) s $(tail -1 runs/$a.log | cut -c1-120)" >> fromq.log; break
  done < $1
  [ $did = 1 ] || exit
done
