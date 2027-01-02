#!/bin/sh
# check.sh [DIR]   is this rented machine good? Runs ON it, beside the program `cardtest` (cardtest.cu) in the same folder; about a minute and a half. DIR (/root): the disk to try.
# One line a part, `ok` or `BAD`, and `GOOD` or `NOT GOOD` at the end (code 1). What is asked, from the environment: CARDS (1), CORES (4), MEM_GB (16), DISK_GB (20), DISK_MBS (300), NET_MBS (40), COPY_GBS (3), DROP (.85: the card's speed at the end against the start), SECS (20, heating the card)
H=$(cd "$(dirname "$0")" && pwd); D=${1:-/root}; W=$D/check.$$; mkdir "$W" || exit 1; trap 'rm -f "$W"/*; rmdir "$W"' EXIT; n=0
say() { case "$*" in ok*) ;; *) n=$((n + 1));; esac; echo "$@"; }
ge() { awk -v a="$1" -v b="$2" 'BEGIN { print (a + 0 >= b + 0 ? "ok" : "BAD") }'; }
# processors: one worker alone, then as many as are promised; the sum of their work tells how many we really have
P=$(awk -v n="$(nproc)" '$1 != "max" && $1 / $2 < n { n = $1 / $2 } END { print int(n + .5) }' /sys/fs/cgroup/cpu.max 2> /dev/null); P=${P:-$(nproc)}; [ "$P" -gt 0 ] || P=$(nproc)
head -c 67108864 /dev/urandom > "$W/z"
work() { k=0; e=$(($(date +%s) + 5)); while [ "$(date +%s)" -lt $e ]; do sha256sum "$W/z" > /dev/null; k=$((k + 1)); done; echo $k; }
one=$(work); i=0; while [ $i -lt "$P" ]; do work > "$W/w$i" & i=$((i + 1)); done; wait; all=$(cat "$W"/w* | awk '{ s += $1 } END { print s }')
r=$(awk -v a="$all" -v o="$one" 'BEGIN { printf "%.1f", a / o }'); say "$(ge "$r" "$(awk -v c="${CORES:-4}" 'BEGIN { print .6 * c }')") processors: $P promised, as good as $r, one hashes $((one * 64 / 5)) MB/s"   # (two threads share a core and clocks fall, so .6)
m=$(cat /sys/fs/cgroup/memory.max 2> /dev/null); t=$(awk '/MemTotal/ { print $2 * 1024 }' /proc/meminfo); m=$(awk -v m="$m" -v t="$t" 'BEGIN { printf "%.0f", (m == "max" || m == "" || m + 0 > t ? t : m) / 1073741824 }'); say "$(ge "$m" "$(awk -v g="${MEM_GB:-16}" 'BEGIN { print .93 * g }')") memory: $m GB"
# disk: room, speed, and the same bytes back
f=$(df -Pk "$D" | awk 'NR == 2 { printf "%d", $4 / 1048576 }'); say "$(ge "$f" "${DISK_GB:-20}") disk room: $f GB"
head -c 1073741824 /dev/urandom > "$W/r"; s=$(sha256sum < "$W/r"); ns() { date +%s%N; }
a=$(ns); dd if="$W/r" of="$W/d" bs=8M oflag=direct 2> /dev/null || dd if="$W/r" of="$W/d" bs=8M conv=fsync 2> /dev/null; b=$(ns); dd if="$W/d" of=/dev/null bs=8M iflag=direct 2> /dev/null; c=$(ns)
w=$(awk -v t=$((b - a)) 'BEGIN { printf "%.0f", 1073.7e9 / t }'); q=$(awk -v t=$((c - b)) 'BEGIN { printf "%.0f", 1073.7e9 / t }'); v=$(ge "$(awk -v a="$w" -v b="$q" 'BEGIN { print a < b ? a : b }')" "${DISK_MBS:-300}"); [ "$(sha256sum < "$W/d")" = "$s" ] || v="BAD (other bytes came back)"; say $v "disk: writes $w, reads $q MB/s"
# the line: eight streams at once for eight seconds from each of two big hosts; the better one counts, and what the hosts answered is shown
best=0; codes=; for u in ${NET_URLS:-https://speed.cloudflare.com/__down?bytes=50000000 https://huggingface.co/datasets/Qualzz20/ATLAS-30K/resolve/main/surfaces/train-00000-of-00059.parquet}; do i=0; a=$(ns)
  while [ $i -lt 8 ]; do curl -sL -m 8 -o /dev/null -w "%{size_download} %{http_code}\n" "$u" > "$W/n$i" & i=$((i + 1)); done; wait; b=$(ns)
  w=$(cat "$W"/n* | awk -v t=$((b - a)) "{ s += \$1 } END { printf \"%.0f\", s * 1e3 / t }"); codes="$codes $w MB/s ($(cat "$W"/n* | awk "{ print \$2 }" | sort -u | tr "\n" " " | sed "s/ $//"))"; [ "$w" -gt $best ] && best=$w; done
say "$(ge "$best" "${NET_MBS:-40}")" "line down:$codes"
# the cards, all at the same time: one power supply and one fan for all
k=$(nvidia-smi -L | grep -c '^GPU'); say "$(ge "$k" "${CARDS:-1}") cards: $k"; i=0; (while [ $i -lt "$k" ]; do { timeout 180 "$H/cardtest" $i "${SECS:-20}" > "$W/c$i" 2>&1 || echo " code $?" >> "$W/c$i"; } & i=$((i + 1)); done; wait) &
while kill -0 $! 2> /dev/null; do nvidia-smi --query-gpu=index,temperature.gpu,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown --format=csv,noheader >> "$W/hot"; sleep 2; done
i=0; while [ $i -lt "$k" ]; do l=$(tr '\n' ' ' < "$W/c$i")
  v=$(echo "$l" | awk -v c="${COPY_GBS:-3}" -v d="${DROP:-.85}" '{ v = / ok / ? "ok" : "BAD"; if (match($0, /tflops=[0-9.]+->[0-9.]+/)) { split(substr($0, RSTART + 7, RLENGTH - 7), q, "->"); if (q[2] < d * q[1]) v = "BAD (slows down)" } if (match($0, /copy_gbs=[0-9.\/]+/)) { split(substr($0, RSTART + 9, RLENGTH - 9), q, "/"); if (q[1] < c || q[2] < c) v = "BAD (slow copies)" } print v }')
  say "$v" "$l $(awk -F', ' -v i=$i '$1 == i { if ($2 > m) m = $2; if ($3 == "Active" || $4 == "Active") h++ } END { printf "hottest=%d braked=%d", m, h }' "$W/hot")"; i=$((i + 1)); done
e=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader | grep -cE '^[1-9]'); [ "$e" = 0 ] || say BAD "$e cards with memory errors of their own count"
[ $n = 0 ] && echo GOOD || { echo "NOT GOOD: $n parts"; exit 1; }
