#!/bin/bash
# startbig.sh: starts the big run once, by itself: BIGREADY (bigprep.sh) and the card through with its queue. The net by the rule written before L's number: over E by .02 and by two paired errors, blank not higher by over two errors: L's net; anything else, a missing score too: the present one.
# L's net costs twice the time and money: that is decided by hand (file /root/ph2/run/netword: L or now); without it the present net starts 20 minutes after L's pass was seen.
# Arm F (E's windows again with "no ink" beside sure blank where no face is clear, beside.py, and --hard 3 --place 1.5) by offrule.py against E, written before F's number: "in" gives the big run the same loss and the filled volumes (/root/lab/bigf; what is not filled by then stays as it is). Everything it decides is in startbig.log
cd /root/ph2/run; . /root/env.sh; B=/root/ph2/big M=/root/maxd H=/root/maxh; say() { echo "$(date -u +%H:%M:%S) $*"; }
busy() { ps -eo args | grep -qE "[o]ut/(first24t?|infer) "; }
S=unseen/pr-L.bin; v=none; idle=0; asked=0; LAST=${LAST:-$(date -u -d '2026-12-27 03:30' +%s)}   # (from then on nothing but the list is waited for: what still runs on the card is ended)
while :; do
  if [ $v = none ] && [ -s $S ] && [ -s unseen/pr-E.bin ]; then
    l=$(python3 $M/tools/ph1/unseen.py --of 0306B,0343 unseen/pr-E.bin $S 2>&1 | grep " MEAN " | tail -1)
    v=$(python3 -c '
import re,sys
m=re.search(r"less first ([+-]?[\d.]+)\+-([\d.]+)\s+blank\s+[\d.]+ % \(([+-]?[\d.]+)\+-([\d.]+)\)",sys.argv[1])
print("unread" if not m else "pass" if (lambda d,e,b,f: d>=.02 and d>2*e and not b>2*f)(*map(float,m.groups())) else "fail")' "$l"); asked=$(date +%s); say "NETRULE L against E: $v ($(echo $l | cut -c1-150))"; fi
  if [ ! -s /root/ph2/run/queue.txt ] && ! busy && ! ps -eo args | grep -qE "[a]rm2.sh|[b]t.sh|[w]aitfill.sh"; then idle=$((idle+1)); else idle=0; fi
  if [ $(date +%s) -ge $LAST ] && grep -q BIGREADY /root/ph2/bigprep.log; then n=now; [ "$(cat netword 2>/dev/null)" = L ] && [ $v = pass ] && n=L; say "LAST: the card is taken now"; : > queue.txt; for k in 'bash next4.sh' 'bash arm2.sh' '/out/first24t? ' '/out/infer '; do for p in $(ps -eo pid,args | awk -v k="$k" '$0 ~ k && !/awk/ {print $1}'); do kill $p 2>/dev/null; done; done; sleep 15; break; fi
  if grep -q BIGREADY /root/ph2/bigprep.log && { grep -q EXTRADONE next.log && [ $idle -ge 2 ] || [ $idle -ge 36 ]; }; then
    n=now; [ $v = pass ] && { w=$(cat netword 2>/dev/null); [ "$w" = L ] && n=L; [ -z "$w" ] && [ $(($(date +%s)-asked)) -lt 1200 ] && { sleep 5; continue; }; }; break; fi
  sleep 5
done
mkdir $B/started 2>/dev/null || { say "BIGSTARTFAILED it was started before"; exit 1; }; ps -eo args | grep -q "[b]igrun.sh $B" && { say "BIGSTARTFAILED it runs"; exit 1; }
(cd keep && md5sum -c s-9000.md5) || { say "BIGSTARTFAILED s-9000"; exit 1; }
s=79; : > $B/set.sh; [ $n = L ] && { s=140; echo "NETX=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1/32,3,4" >> $B/set.sh; }
f=out; [ -s unseen/pr-F.bin ] && { r=$(python3 $H/tools/ens/offrule.py unseen/pr-E.bin unseen/pr-F.bin); f=$(echo "$r" | tail -1); say "OFFRULE F against E: $(echo $r)"; }
if [ "$f" = in ]; then
  echo "M=$H MORE='--hard 3 --place 1.5'" >> $B/set.sh; c=; for x in /root/lab/bigf/ens-*.txt; do x=$(basename $x .txt); [ -d /root/lab/bigf/$x.zarr ] && c="$c;s#/root/lab/big/$x.zarr#/root/lab/bigf/$x.zarr#"; done
  for l in $B/big.lst $B/big-[0-9][0-9].lst; do sed "${c#;}" $l > $l.f && [ $(wc -l < $l) = $(wc -l < $l.f) ] && mv $l.f $l; done; say "filled volumes for $(grep -c /lab/bigf/ $B/big.lst) windows, $(grep -c /lab/big/ $B/big.lst) as they were"; fi
W=$(wc -l < $B/big.lst) P=$(ls $B/big-[0-9][0-9].lst | wc -l); e=$(($(date +%s)+W*s/100+P*480+10800)); [ $e -gt $(cat /root/deadline) ] && echo $e > /root/deadline
say "BIGSTART net $n (L: $v), loss $f, $W windows, $P parts; hard stop $(date -u -d @$(cat /root/deadline) '+%d %b %H:%M') UTC"
exec bash $M/tools/ens/bigrun.sh $B keep/s-9000.nwc 9000 > $B/bigrun.log 2>&1 < /dev/null
