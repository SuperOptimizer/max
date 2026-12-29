#!/bin/bash
# tests/guard.sh DIR: tools/guard.sh against a made-up trainer that dies, hangs or ends as told: restarts, the crops' shift, the limit of three, a switch of lists left alone, a hang killed, the end seen. No GPU
G=$(cd "$(dirname "$0")/.." && pwd)/tools/guard.sh; D=$1; mkdir -p "$D/bin"; D=$(cd "$D" && pwd); bad=0
command -v setsid > /dev/null || { printf '#!/bin/bash\nexec "$@"\n' > "$D/bin/setsid"; chmod +x "$D/bin/setsid"; export PATH="$D/bin:$PATH"; }
cat > "$D/long.sh" <<'L'
# long.sh LIST STEPS --skip N: goes on from the last checkpoint (every 10 steps) and does what the next line of $R/plan says: "die N", "hang N" or "end"
read -r w a < "$R/plan"; sed -i 1d "$R/plan"; s=$(cat "$O/ck"); echo "$1 $*" >> "$R/calls"; echo "start" >> "$O/starts.log"; [ "$w" = end ] && a=$2
( while [ "$s" -lt "$a" ]; do s=$((s + 1)); printf '%s\t1.0\n' "$s" >> "$O/train.tsv"; [ $((s % 10)) = 0 ] && echo "$s" > "$O/ck"; done; echo "last words of $w at $s" >> "$R/ink-l1.log"; [ "$w" = hang ] && exec sleep 300 ) & echo $! > "$R/pid"; wait
L
printf '#!/bin/bash\nkill -0 "$(cat "$R/pid")" 2> /dev/null\n' > "$D/alive"; printf '#!/bin/bash\nkill -9 "$(cat "$R/pid")"\n' > "$D/kill"; chmod +x "$D/alive" "$D/kill"
new() { export R="$D/$1" O="$D/$1/o"; rm -rf "$R"; mkdir -p "$O"; echo a.tsv > "$R/list"; echo 0 > "$O/ck"; echo 0 > "$R/pid"; shift; printf '%s\n' "$@" > "$R/plan"; }
run() { LONG="$D/long.sh" ALIVE="$D/alive" KILL="$D/kill" EVERY=1 GRACE=1 timeout "${T:-60}" bash "$G" 100; echo $? > "$R/rc"; }
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; bad=1; cat "$R/guard.log" "$R/calls"; fi; }
new two "die 25" "die 47" end; LONG= bash "$D/long.sh" a.tsv 100; run; ok "dies twice, is started twice from the checkpoint, ends" '[ $(cat $R/rc) = 0 ] && [ $(grep -c "" $R/calls) = 3 ] && grep -q "skip 163000" $R/calls && grep -q "skip 166000" $R/calls && [ $(tail -n 1 $O/train.tsv | cut -f1) = 100 ] && grep -q "dead at step 25, start 1 of 3; its last words: last words of die at 25" $R/guard.log'
new four "die 5" "die 15" "die 16" "die 17" end; bash "$D/long.sh" a.tsv 100; run; ok "a fourth death is left alone" '[ $(cat $R/rc) = 1 ] && [ $(grep -c "" $R/calls) = 4 ] && grep -q "a fourth time" $R/guard.log'
new hang "hang 30" end; bash "$D/long.sh" a.tsv 100 & sleep 2; touch -d "-30 min" "$O/train.tsv" "$O/starts.log"; run; ok "a hang is killed and started again" '[ $(cat $R/rc) = 0 ] && grep -q "no step for 20 min at 30: killed" $R/guard.log && [ $(grep -c "" $R/calls) = 2 ]'
new switch "hang 40" "hang 45"; bash "$D/long.sh" a.tsv 100 & sleep 2; (T=9 run) & sleep 3.2; bash "$D/kill"; echo b.tsv > "$R/list"; sleep .6; bash "$D/long.sh" b.tsv 100 & sleep 8; ok "a switch of lists is not a death" '[ $(grep -c "" $R/calls) = 2 ] && ! grep -q dead $R/guard.log'; bash "$D/kill"
new stop "die 5" end; bash "$D/long.sh" a.tsv 100; touch "$R/stop"; T=5 run; ok "stop: no more starts" '[ $(grep -c "" $R/calls) = 1 ]'
new join "hang 30" end; mkdir -p "$O/keep"; bash "$D/long.sh" a.tsv 100 & sleep 2; echo ck > "$O/last.nwc"; cp "$O/last.nwc" "$O/keep/20.nwc"; echo l > "$R/b.tsv"; (T=14 run) &
export ROUND=10 LONG="$D/long.sh" PID="cat $R/pid" WAIT=1; bash "${G%guard.sh}m-switch.sh" 10 "$R/a.tsv" 100 2> /dev/null & sleep 1; bash "${G%guard.sh}m-switch.sh" 20 "$R/b.tsv" 130 & sleep 3
ok "a second switch replaces the first; none before the score" 'grep -q "for 10 gives way" $O/starts.log && [ $(grep -c "" $R/calls) = 1 ]'; printf '20\tscore\n' > "$O/val.tsv"; sleep 9
ok "at the score: new list, new length, no death seen by the guard" '[ "$(tail -n 1 $R/calls)" = "$R/b.tsv $R/b.tsv 130" ] && [ $(tail -n 1 $O/train.tsv | cut -f1) = 130 ] && [ $(cat $R/steps) = 130 ] && ! grep -q dead $R/guard.log && grep -q "at its end, step 130" $R/guard.log'
new mid "hang 30" end; mkdir -p "$O/keep"; LONG= bash "$D/long.sh" a.tsv 100 & sleep 2; echo ck16 > "$O/last.nwc"; echo l > "$R/b.tsv"; PID="cat $R/pid" AFTER=50 bash "${G%guard.sh}m-switch.sh" 16 "$R/b.tsv" 60 & sleep 3
ok "a step that is not scored: no switch before its checkpoint is sure" '[ $(grep -c "" $R/calls) = 1 ] && [ ! -e $O/keep/16.nwc ]'; printf '66\t1.0\n' >> "$O/train.tsv"; sleep 6
ok "... then its checkpoint is kept and the list changes" 'cmp -s $O/keep/16.nwc $O/last.nwc && [ "$(cat $R/list)" = "$R/b.tsv" ] && [ "$(tail -n 1 $R/calls)" = "$R/b.tsv $R/b.tsv 60" ]'
unset LONG PID WAIT; exit $bad
