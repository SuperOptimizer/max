#!/bin/bash
# home.sh NAME..: saves of /root/ph1/keep home, 32 MB a piece (the line resets on long copies), whole only if the md5 agrees
D=../runs/ph1; mkdir -p $D; R="sh ../r.sh"
for n in "$@"; do
  [ -f $D/$n.nwc ] && continue; read -r m _ <<< "$($R "cat /root/ph1/keep/$n.md5" </dev/null)"; s=$($R "stat -c %s /root/ph1/keep/$n.nwc" </dev/null); [ -n "$m" ] && [ -n "$s" ] || { echo "$n: not there"; continue; }
  k=$(( (s + 33554431) / 33554432 )); mkdir -p $D/$n.p
  for t in 1 2 3 4 5 6; do for i in $(seq 0 $((k-1))); do w=$(( i == k-1 ? s - i*33554432 : 33554432 )); f=$D/$n.p/$i; [ "$(stat -c %s $f 2>/dev/null)" = $w ] || $R "dd if=/root/ph1/keep/$n.nwc bs=32M skip=$i count=1 2>/dev/null" </dev/null > $f 2>/dev/null; done; done
  for i in $(seq 0 $((k-1))); do cat $D/$n.p/$i; done > $D/$n.part
  if [ "$(md5sum < $D/$n.part | cut -d' ' -f1)" = "$m" ]; then mv $D/$n.part $D/$n.nwc; echo "$m  $n.nwc" > $D/$n.md5; for i in $(seq 0 $((k-1))); do rm $D/$n.p/$i; done; rmdir $D/$n.p; echo "$n home, md5 $m"; else echo "$n: md5 differs, pieces kept"; fi
done
