#!/bin/bash
# m-switch.sh STEP LIST TOTAL (on the ink machine): when STEP is scored and its checkpoint kept, the run stops and goes on from it with LIST, to TOTAL steps. One at a time: a second one armed for any step replaces the first ($R/switch holds
# the living one's number). R, O, LONG, PID, WAIT: for the test (tests/guard.sh)
R=${R:-/root}; o=${O:-$R/runs/ink-l1}; LONG=${LONG:-/root/max/tools/long.sh}; PID=${PID:-pgrep -x train}; echo $$ > "$R/switch"
say() { echo "$(date) $*" >> "$o/starts.log"; }
say "armed for $1 with $2 $(md5sum < "$2" | cut -c1-8), to $3 steps"
if [ $(($1 % ${ROUND:-10000})) != 0 ]; then   # a step that is saved (every 2,000) but not scored: its checkpoint is taken here, 100 steps later, as long.sh does for the scored ones
  until s=$(tail -n 1 "$o/train.tsv" | cut -f1); [ "${s:-0}" -ge $(($1 + ${AFTER:-100})) ]; do sleep "${WAIT:-5}"; [ "$(cat "$R/switch")" = $$ ] || { say "the switch for $1 gives way to another"; exit 0; }; done
  cp "$o/last.nwc" "$o/keep/$1.t" && mv "$o/keep/$1.t" "$o/keep/$1.nwc"
fi
[ $(($1 % ${ROUND:-10000})) != 0 ] || until grep -q "^$1	" "$o/val.tsv" 2>/dev/null && [ -s "$o/keep/$1.nwc" ] && [ "$(stat -c %s "$o/keep/$1.nwc")" = "$(stat -c %s "$o/last.nwc")" ]; do sleep "${WAIT:-5}"; [ "$(cat "$R/switch")" = $$ ] || { say "the switch for $1 gives way to another"; exit 0; }; done
[ "$(cat "$R/switch")" = $$ ] || exit 0
cmp -s "$o/keep/$1.nwc" "$o/last.nwc" || { say "last.nwc is not step $1: no switch"; exit 1; }
touch "$R/switching"; echo "$2" > "$R/list"; echo "$3" > "$R/steps"; p=$($PID); [ -n "$p" ] && kill $p; while [ -n "$p" ] && kill -0 $p 2>/dev/null; do sleep 1; done; sleep "${WAIT:-4}"; rm -f "$R/switch"
cd "$R"; nohup setsid bash "$LONG" "$2" "$3" > /dev/null 2>&1 < /dev/null &
