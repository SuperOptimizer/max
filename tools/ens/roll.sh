#!/bin/bash
# roll.sh DIR PARTS [AHEAD 3, or the number in DIR/ahead]: the long run's scans as they are used: for each part big-NN.lst what is not at hand is fetched, big-NN.ok says that havit.py found all; never more than AHEAD parts past the one that trains (DIR/now). With less than ROOM GB free (or a file "punch" here) what no part ahead and no scored place needs is punched out, but not of scans that a label builder still reads. KEEPL: lists that always stay
cd "$1"; N=$2 A=${3:-3}; T=${M:-/root/maxd}/tools/ph2; export SCANS=/root/scans VOLGET=/root/scans; say() { echo "$(date -u +%H:%M:%S) $*"; }; room() { df --output=avail -BG /root | tail -1 | tr -dc 0-9; }
for p in $(seq 0 $((N-1))); do k=$(printf %02d $p); L=big-$k.lst
  until [ $p -le $(($(cat now) + $(cat ahead 2>/dev/null || echo $A))) ]; do sleep 5; done; [ -e big-$k.ok ] && continue
  while [ $(room) -lt 55 ] && [ $p -gt $(($(cat now) + 1)) ]; do sleep 20; done
  if [ -e punch ] || [ $(room) -lt ${ROOM:-90} ]; then K=; for q in $(seq $(cat now) $((p+1))); do f=big-$(printf %02d $q).lst; [ -e $f ] && K="$K $f"; done; 
    O=$(for x in $(cat /root/sh/lanes.run /root/sh/lanes.txt 2>/dev/null | tr ' ' '\n' | grep '[.]20' | sort -u); do [ -s /root/lab/big/ens-$x.txt ] || echo ${x##*.}; done | sort -u); O=$(cut -d' ' -f5 $K | grep -oE '/20[0-9]{12}-' | tr -d '/-' | sort -u | grep -vxF "${O:-none}" | paste -sd,)   # (a scan that a label builder still reads stays whole)
    [ -n "$O" ] && ONLY=$O nice python3 $T/punch.py $K $KEEPL --do | tail -1; fi
  for t in 1 2 3; do nice python3 $T/havit.py $L > big-$k.have && break; [ $t = 3 ] && { say "ROLLFAILED $k $(tail -1 big-$k.have)"; exit 1; }; nice python3 $T/fetch.py $L.missing/list.tsv 32 | tail -1; done
  echo ok > big-$k.ok; say "part $k at hand; $(df -BG --output=avail /root | tail -1 | tr -d ' ') free"
done; say ROLLDONE
