#!/bin/bash
# decide.sh: the start save by plan3's rule once S60 and the start are read on 0211's held-out columns: S60 if it beats the start there by two paired errors (it is not more than one under it on the pair: -.002 +- .005), else big-07; then the long run begins
cd /root/arm; D=/root/arm/long2; until grep -q "COLUMNS start, S42, S60" finish.log; do sleep 1; done; l=$(grep '^all' stroke/last.txt); echo "$(date -u +%T) $l"
w=$(echo "$l" | python3 -c "
import re,sys; m=re.search(r'S60\s+[\d.]+\+-[\d.]+\s+\(([+-][\d.]+)\+-([\d.]+)\)',sys.stdin.read()); d,e=float(m[1]),float(m[2]); print('S60' if d>=2*e and d>0 else 'big-07')")
case "$w" in S60) F=/root/arm/stroke/keep/S60.nwc B=un/S60.bin;; big-07) F=/root/ph2/long/keep/big-07.nwc B=/root/ph2/long/un/big-07.bin;; *) echo "DECIDEFAILED '$w'"; exit 1;; esac
[ -s $B ] && cp $B un/start.bin || { echo "DECIDEFAILED no $B"; exit 1; }; echo "the start is $w; 0211: $l" > $D/look/start.txt; [ -e $D/part-00.ok ] || { echo "DECIDEFAILED part 0 is not there"; exit 1; }
echo "$(date -u +%T) START from $w"; cd $D; LAST=1798465500 setsid nohup bash contrun.sh $D $F > contrun.log 2>&1 < /dev/null &
