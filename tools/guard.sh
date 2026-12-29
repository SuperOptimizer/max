#!/bin/bash
# guard.sh STEPS (on the ink machine, beside long.sh): starts the long run again when its trainer has died, at most three times, from the last checkpoint. Looks every 30 s; the trainer must be gone twice running and the run short of STEPS ($R/steps, if there, goes before it). The list is the one named in $R/list. Each new start draws its crops 3,000 steps further on in the shuffled order, past the crop that killed it.
# A trainer that has written no step for 20 min is killed and counts as dead. $R/stop: no more starts. For 3 min after a switch of lists has stopped the trainer ($R/switching) it waits. What it does goes to guard.log. R, O, LONG, ALIVE, KILL, EVERY and STUCK are for the test (tests/guard.sh)
R=${R:-/root}; O=${O:-$R/runs/ink-l1}; LONG=${LONG:-/root/max/tools/long.sh}; ALIVE=${ALIVE:-pgrep -x train}; KILL=${KILL:-pkill -9 -x train}; EVERY=${EVERY:-30}; STUCK=${STUCK:-20}; n=0 gone=0
step() { tail -n 1 "$O/train.tsv" 2>/dev/null | cut -f1; }
total() { cat "$R/steps" 2>/dev/null || echo "$1"; }   # (a switch may change the run's length)
say() { echo "$(date) $*" >> "$R/guard.log"; }
say "on, list $(cat "$R/list"), at step $(step)"
while sleep "$EVERY"; do
  s=$(step); case $s in ''|*[!0-9]*) s=0;; esac
  if $ALIVE > /dev/null 2>&1; then
    gone=0; [ -n "$(find "$O/train.tsv" -mmin +"$STUCK" 2>/dev/null)" ] && [ -z "$(find "$O/starts.log" -mmin -"$STUCK" 2>/dev/null)" ] && { say "no step for $STUCK min at $s: killed"; $KILL; }
    continue
  fi
  [ "$s" -ge "$(total "$1")" ] && { say "the run is at its end, step $s"; exit 0; }
  { [ -e "$R/stop" ] || [ -n "$(find "$R/switching" -mmin -3 2>/dev/null)" ]; } && { gone=0; continue; }
  gone=$((gone + 1)); [ $gone -lt 2 ] && continue
  [ $n -ge 3 ] && { say "dead a fourth time, at step $s: left alone"; exit 1; }
  n=$((n + 1)) gone=0; say "dead at step $s, start $n of 3; its last words: $(tail -n 1 "${LOG:-$R/ink-l1.log}" | cut -c1-200)"
  nohup setsid bash "$LONG" "$(cat "$R/list")" "$(total "$1")" --skip $((160000 + 3000 * n)) > /dev/null 2>&1 < /dev/null &
  sleep "${GRACE:-60}"
done
