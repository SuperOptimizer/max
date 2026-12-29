#!/bin/bash
# memgap.sh: (called by long.sh before the trainer starts, if /root/memgap is there; never beside a trainer) tests nearly all memory with three memjail.py at once, 6 min at most; bad pages stay held. The guard starts nothing meanwhile (/root/stop)
rm -f /root/memgap; [ -z "$GB" ] && pgrep -x train > /dev/null && exit 0
touch /root/stop; g=${GB:-$(awk '/MemAvailable/ { print int(($2 / 1048576 - 9) / 3) }' /proc/meminfo)}; echo "$(date) gap: 3 x $g GB" >> /root/memgap.log
for k in 1 2 3; do nohup setsid python3 /root/max/tools/memjail.py $g > /root/memgap-$k.log 2>&1 < /dev/null & done
for i in $(seq 180); do sleep 2; [ "$(grep -l holding /root/memgap-[123].log | wc -l)" = 3 ] && break; done
for k in 1 2 3; do grep -q holding /root/memgap-$k.log || echo "$k did not finish" >> /root/memgap.log; done
for p in $(pgrep -f "tools/memjail.py $g\$"); do k=$(readlink /proc/$p/fd/1); grep -q "holding" "$k" || kill $p; done
tail -qn 1 /root/memgap-[123].log >> /root/memgap.log; echo "$(date) gap over" >> /root/memgap.log; rm -f /root/stop
