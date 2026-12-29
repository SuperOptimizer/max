#!/bin/bash
# keepsaves.sh DIR [EVERY 4000 [KEEP 4]]: a hard link of every save of a run (DIR/run/last.nwc, renamed into place by the trainer, so an old one stays whole) as DIR/avg/STEP.nwc, the newest KEEP; bigrun.sh and still.sh take their mean of the weights from them
cd "$1" || exit 1; E=${2:-4000} N=${3:-4}; mkdir -p avg; i=$(stat -c %i run/last.nwc)
while :; do n=$(stat -c %i run/last.nwc 2>/dev/null); if [ -n "$n" ] && [ "$n" != "$i" ]; then
    s=$(tail -n 1 run/train.tsv | cut -f1); s=$((s/E*E)); f=avg/$(printf %06d $s).nwc; [ -e $f ] || { ln run/last.nwc $f && echo "$(date -u +%H:%M:%S) kept $f"; }; i=$n
    for o in $(ls avg | grep -E '^[0-9]{6}[.]nwc$' | sort | head -n -$N); do rm "avg/$o"; done; fi; sleep 5; done
