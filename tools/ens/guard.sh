#!/bin/bash
# guard.sh: the trainer's memory and disk come first. Under LOW GB available, or under DLOW GB of disk, the newest label lane ends (its process group; finished sheets stay, its volume's lock goes; for the disk its scan's unpacked chunks too, if no other lane reads them); its line returns to
# lanes.txt, from which a lane starts again once HIGH GB of memory and DHIGH GB of disk have been free for a minute, MAXL lanes at the most
LOW=${LOW:-25} HIGH=${HIGH:-62} MAXL=${MAXL:-3} DLOW=${DLOW:-40} DHIGH=${DHIGH:-60}; cd /root/sh; echo -900 > /proc/self/oom_score_adj; calm=0; say() { echo "$(date -u +%H:%M:%S) $*" >> log/guard.log; }; touch lanes.txt lanes.run
av() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }; dk() { df --output=avail -BG /root | tail -1 | tr -dc 0-9; }
while :; do
  while read -r g l; do [ -n "$g" ] && ! kill -0 -- -$g 2>/dev/null && sed -i "/^$g /d" lanes.run; done < <(cat lanes.run)
  a=$(av) d=$(dk); if { [ $a -lt $LOW ] || [ $d -lt $DLOW ]; } && [ -s lanes.run ]; then
    calm=0; r=$(tail -n 1 lanes.run); g=${r%% *}; l=${r#* }; w=$(ps -eo pgid,args | awk -v g=$g '$1==g && $4 ~ /lab.sh$/ {print $5} $1==g && $3 ~ /lab.sh$/ {print $4}' | head -1); kill -TERM -- -$g; sleep 1; kill -KILL -- -$g 2>/dev/null; sed -i '$d' lanes.run
    set -- $l; for x in "${@:3}"; do [ -e rawb/ens-$x.lock ] && ! ps -eo args | grep -q "[l]ab.sh $x" && rmdir rawb/ens-$x.lock; done; echo "$l" >> lanes.txt
    i=${w##*.}; [ $d -lt $DLOW ] && [ -n "$i" ] && [ -d /root/plain/$i ] && ! ls -d rawb/ens-*.$i.lock > /dev/null 2>&1 && rm -r /root/plain/$i
    say "$a GB available, $d GB of disk: lane $1 ended (${w:-between sets}), $(av) and $(dk) GB now"; sleep 5; continue; fi
  [ $a -ge $HIGH ] && [ $d -ge $DHIGH ] && calm=$((calm+1)) || calm=0
  if [ $calm -ge 20 ] && [ -s lanes.txt ] && [ $(wc -l < lanes.run) -lt $MAXL ]; then
    l=$(head -n 1 lanes.txt); sed -i 1d lanes.txt; set -- $l; setsid bash labq.sh $l >> log/q$1.log 2>&1 < /dev/null & g=$!; echo "$g $l" >> lanes.run; say "$a GB available: lane $1 begun"; calm=0; fi
  sleep 3
done
