#!/bin/bash
# next4.sh: the lines of queue.txt in turn, NAME LIST and settings each, by arm2.sh, or sh:COMMAND; a line may be added at any time; END ends it. In /root/ph2/run
cd /root/ph2/run
while :; do
  l=$(head -n 1 queue.txt 2>/dev/null); [ -n "$l" ] || { sleep 5; continue; }; [ "$l" = END ] && break
  sed -i 1d queue.txt; echo "$(date -u +%H:%M) $l"; case $l in sh:*) bash -c "${l#sh:}" < /dev/null; continue;; esac
  set -- $l; n=$1 f=$2; shift 2; env "$@" bash arm2.sh $n $f > arm-$n.log 2>&1 < /dev/null; tail -n 1 arm-$n.log
done; echo NEXTDONE
