#!/bin/sh
# gpu.sh NAME MINUTES CMD...   run CMD on this computer's card behind the common lock, and write down who waited and who held it
# gpu.sh who [N]               the last lines of the list: who asks, holds, is done
# First come, first served. The lock is the one everybody uses (win/gpu.lock), so plain flock calls and this script keep out of each other's way.
# MINUTES is what you promise to take: nothing is killed, but the list shows who went over.
# The queue: a waiter keeps the lock of a file of its own, gpu.queue/TIME-PID, until its job is done, and waits for every older one to come
# free. A waiter that dies lets go of its file, so it holds nobody up, and what is left of it does not start its job.
W=${GPU_DIR:-$(cygpath -m "$HOME" 2> /dev/null || echo "$HOME")/win}; L=$W/gpu.lock; G=$W/gpu.log; F=${FLOCK:-$W/mcc/bin/flock.exe}; Q=$W/gpu.queue
say() { echo "$(date -u +%dT%H:%M:%S) $*" >> "$G"; }
older() { for x in "$Q"/*; do x=${x##*/}; [ "$x" = "$1" ] && break; [ "$x" = '*' ] || echo "$x"; done; } # (names sort by time)
left() { "$F" -n "$Q/$1" true && { rm -f "$Q/$1"; say "$2 went away while waiting"; exit 1; }; } # our file is free: the waiter whose child this is was stopped
case $1 in
who) tail -n "${2:-15}" "$G"; exit;;
-wait) # TICKET NAME MINUTES ASKED-AT CMD...: our file is ours; wait for the older ones, then for the card
  k=$2; for x in $(older "$k"); do "$F" "$Q/$x" true; rm -f "$Q/$x"; done 2> /dev/null
  left "$k" "$3"; shift; exec "$F" "$L" sh "$0" -card "$@";;
-card) left "$2" "$3"; shift 2; set -- -in "$@";; # TICKET NAME ..: the card is ours, if we are still wanted
esac
if [ "$1" = -in ]; then # NAME MINUTES ASKED-AT CMD...
  n=$2 m=$3 q=$4; shift 4; s=$(date +%s); say "$n HOLDS, waited $((s - q)) s, for $m min"
  "$@"; r=$?
  t=$(($(date +%s) - s)); o=; [ $t -gt $((m * 60)) ] && o=" OVER ITS TIME"
  say "$n done, held $t s, code $r$o"; exit $r
fi
[ $# -ge 3 ] || { sed -n '2,8p' "$0"; exit 2; }
n=$1 m=$2; shift 2; mkdir -p "$Q"; k=$(date +%s%N)-$$
b=0; for x in $(older "$k"); do if "$F" -n "$Q/$x" true; then rm -f "$Q/$x"; else b=$((b + 1)); fi; done 2> /dev/null
say "$n asks, $m min, behind $b: $(echo "$*" | cut -c1-90)"
exec "$F" "$Q/$k" sh "$0" -wait "$k" "$n" "$m" "$(date +%s)" "$@"
