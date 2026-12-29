#!/bin/bash
# slabq.sh QUEUE: (on the bench's machine, in /root) slabnet.py's arms in turn, a line each: ARM ARGS..; one done (sruns/ARM.done) is not run again, lines added meanwhile are taken up. sruns/ARM.log, slabq.log
cd /root; mkdir -p sruns
while :; do
  did=0
  while read -r a args; do
    [ -z "$a" ] || [ "${a:0:1}" = "#" ] || [ -e sruns/$a.done ] || [ -e sruns/$a.bad ] && continue
    t0=$(date +%s); did=1; venv/bin/python max/tools/gen/slabnet.py $a $args < /dev/null > sruns/$a.log 2>&1; rc=$?
    [ $rc = 0 ] && touch sruns/$a.done || touch sruns/$a.bad
    echo "$(date +%H:%M) $a rc $rc $(( $(date +%s) - t0 )) s $(tail -1 sruns/$a.log | cut -c1-120)" >> slabq.log
    break
  done < $1
  [ -e stopq ] && exit
  [ $did = 1 ] || sleep 10
done
