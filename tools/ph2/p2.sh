#!/bin/bash
# p2.sh START.nwc HIDE: phase 2's long run (docs/ink3d.md): the mix at 2.4 um, up to 30,000 steps of 1024^3, each line of mix.lst one step, in order (then from the front, turned and mirrored anew). The rate stands still to 18,000 and falls to 30,000. At 3,000 a glance at the unseen scrolls alone. What is looked at from 6,000 on is the mean of the averaged weights over the last 1,500 steps (the full rate's swing taken out); the save itself is told beside it. Under .725 at 6,000 (WAIT): on to 9,000; still under it there: a branch with the rate down in 800 steps, as the trial's, must beat the trial's .725 by .006, or the run stops; p4h is read there too. A look every 6,000 steps: the held-out p4h boxes, 0306B and 0343
# (unseen), whether every layer moves, how far it looks (reach24), and what is lost without the blocks at the bottom (attention or, NET=../N,W,2, one level more; cutatt.py). Then rule.py says GO; or ENOUGH, from 18,000 on, when the best mean of the two unseen scrolls gained less than .006 in the last 6,000 steps: the rate then falls to its floor in 3,000 steps, a last look, the end; the saves
# around its best look are scored; or STOP and why: the script ends and somebody decides. If 30,000 is still over 18,000 by .006 (LONGER), it goes on to 45,000, at half the rate to 36,000, then falling. Goes on where it stopped: a save in keep/ is not made again, a look that was done
# is not repeated; OVER="6000" passes a stop that was lifted. LONG=1 or 0: the length, not left to the rule. In /root/ph2/run (mix.lst, mix.boxes, val.lst)
cd ${RUN:-/root/ph2/run}; W=$PWD; ln -sfn $W /root/ph1; . /root/env.sh; export NWC_STORE_BF16=${STORE:-40} NWC_VRAM=30000M; M=/root/max; B=$M/out/first24; mkdir -p keep unseen wlr
NET=${NET:-8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384}; START=$1 HIDE=${2:-0} U=${U:-6000}; STEPS=$((U*5)) FLAT=$((U*3)) LR=${LR:-1e-3}   # (U: the steps between looks; smaller ones to try the script)
D="--degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p 1024"
say() { echo "$(date -u +%H:%M) $*"; }
fail() { say "PH2FAILED $*"; exit 1; }
keep() { cp "$1" keep/$2.t && cmp "$1" keep/$2.t && mv keep/$2.t keep/$2.nwc && (cd keep && md5sum $2.nwc > $2.md5) && python3 $M/tools/ckcheck.py keep/$2.nwc | tail -1 | grep -q WHOLE || fail "the save $2 is not whole"; }
worth() {   # NAME: the same places without what the blocks at the bottom add: unseen/NAME-cut.bin (0306B, 0343), unseen/p-NAME.bin and p-NAME-cut.bin (Paris 4's scored windows, for their hidden places)
  python3 $M/tools/ph2/cutatt.py keep/$1.nwc $W/cut 0 > /dev/null || fail "worth $1"
  for q in "p4val keep/$1 p-$1" "p4val cut-notr p-$1-cut" "val cut-notr $1-cut"; do set -- $q; [ -s unseen/$3.bin ] || { $B score $1.lst unseen/$3.d --from $2.nwc $D --rim 32 --hide 1 > unseen/$3.log 2>&1 || fail "unseen $3: $(tail -2 unseen/$3.log)"; mv unseen/$3.d/val-0.bin unseen/$3.bin; }; done
  rm $W/cut-notr.nwc
}
p4() {   # NAME: the net keep/NAME.nwc on the held-out p4h boxes: look-NAME.txt, and whether its neighbouring windows agree: level-NAME.txt
  [ -s look-$1.txt ] || { EV="--raw wlr/$1" bash $M/tools/ph1/ev.sh $1 keep/$1.nwc $NET > look.t 2>&1 || fail "look $1: $(tail -2 look.t)"; mv look.t look-$1.txt
    python3 $M/tools/ph2/winlevel.py wlr/$1 192 > level-$1.txt 2>&1; rm -r "$W/wlr/$1"; }
}
look() {   # NAME: every figure rule.py wants
  p4 $1
  [ -s unseen/$1.bin ] || { $B score val.lst unseen/$1.d --from keep/$1.nwc $D --rim 32 --hide 1 > unseen/$1.log 2>&1 || fail "unseen $1: $(tail -2 unseen/$1.log)"; mv unseen/$1.d/val-0.bin unseen/$1.bin; }
}
links() {   # hard links of last.nwc (a save replaces it by a rename): every 1,500th step's in avg/, for the end; in near/ the last three of every 500th, for a look's mean
  local t n; mkdir -p avg near; while :; do t=$(grep -a '^step' s.log 2>/dev/null | tail -1 | awk '{print $2}'); n=$(( ${t:-0} / 500 * 500 ))
    if [ $n -gt 0 ] && [ $((t-n)) -ge 30 ] && [ $((t-n)) -lt 450 ]; then [ $((n%1500)) != 0 ] || [ -e avg/s-$n.nwc ] || ln s/last.nwc avg/s-$n.nwc; [ -e near/s-$n.nwc ] || { ln s/last.nwc near/s-$n.nwc; [ ! -e near/s-$((n-1500)).nwc ] || rm near/s-$((n-1500)).nwc; }; fi; sleep 40; done
}
links & LK=$!; trap 'kill $LK 2>/dev/null' EXIT
[ -s keep/start.nwc ] || keep "$START" start
[ -s unseen/p1best.bin ] || { [ -s keep/p1-1500.nwc ] && ! cmp -s keep/p1-1500.nwc keep/start.nwc && NET0=${NET0:-8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384} && $B score val.lst unseen/p1best.d --from keep/p1-1500.nwc ${D/$NET/$NET0} --rim 32 --hide 1 > unseen/p1best.log 2>&1 && mv unseen/p1best.d/val-0.bin unseen/p1best.bin; }
look start; [ -s unseen/p1best.bin ] || cp unseen/start.bin unseen/p1best.bin; say "START $(grep '^start ' look-start.txt | tr -s ' ') | $(python3 $M/tools/ph1/unseen.py --of 0306B,0343 unseen/start.bin | grep MEAN | tr -s ' ' | cut -c1-60)"
train() {   # .. to step $1; a window that does not fit the card is written down and passed over, the run goes on from its last save (every 500 steps)
  local t n; for t in 1 2 3 4 5; do
    $B train ${MIX:-mix.lst} s --hold mix.boxes $D --from keep/start.nwc --heads .2 --lr $LR --hide $HIDE --curve .08 --workers ${WK:-8} --steps $STEPS --flat $FLAT --stop $1 --save 500 --warmup 300 --ramp ${RAMP:-99} --seed 43 >> s.log 2>&1 && return 0
    tail -6 s.log | grep -qE "does not fit|bytes of device memory refused" || return 1; n=$(cat s/at); echo $n >> s/skip.txt; say "PASSED OVER: the window of step $((n+1)) did not fit the card"; done; return 1
}
unseen() {   # NAME NET.nwc: a net on the unseen scrolls: unseen/NAME.bin; their mean in G
  [ -s unseen/$1.bin ] || { $B score val.lst unseen/$1.d --from $2 $D --rim 32 --hide 1 > unseen/$1.log 2>&1 || fail "unseen $1: $(tail -2 unseen/$1.log)"; mv unseen/$1.d/val-0.bin unseen/$1.bin; }
  G=$(python3 $M/tools/ph1/unseen.py --of 0306B,0343 unseen/$1.bin | awk '$2=="MEAN" {print $3}')
}
told() { python3 $M/tools/ph1/unseen.py --of 0306B,0343 unseen/start.bin unseen/$1.bin | grep "$1.bin" | grep "MEAN\|AT5" | tr -s ' ' | tr '\n' ' '; }
reach() {   # STEP: train to there; keep/s-STEP.nwc, the save, and keep/m-STEP.nwc, the mean of its averaged weights and of those 500, 1,000 and 1,500 steps before: the net that is looked at
  local n=$1 k f=""; [ -s keep/s-$n.nwc ] || { say "to step $n of $STEPS, the rate falls from $FLAT"; train $n || fail "$(tail -2 s.log)"; keep s/last.nwc s-$n; }
  [ -s keep/m-$n.nwc ] || { for k in $((U/4)) $((U/6)) $((U/12)); do [ ! -s near/s-$((n-k)).nwc ] || f="$f near/s-$((n-k)).nwc"; done; python3 $M/tools/ph2/meanof.py keep/m-$n.t $f keep/s-$n.nwc > keep/m-$n.log 2>&1 && mv keep/m-$n.t keep/m-$n.nwc || fail "mean $n: $(tail -1 keep/m-$n.log)"; say "$(cut -d' ' -f2- keep/m-$n.log)"; (cd keep && md5sum m-$n.nwc > m-$n.md5); }
}
glance() {   # STEP: train to there and read the unseen scrolls alone, the save and the mean: the mean's in G
  local n=$1; reach $n; unseen s-$n keep/s-$n.nwc; unseen m-$n keep/m-$n.nwc; say "GLANCE $n: the save $(told s-$n)| the mean $(told m-$n)"
}
paris() {   # STEP LAST: p4h between two looks (and that of the glance at 3,000, once): does it rise or fall? Its stop, as rule.py has it
  local n=$1; [ ! -s keep/m-$((U/2)).nwc ] || p4 m-$((U/2)); p4 m-$n; python3 $M/tools/ph2/rule.py $n 0 $((U*2)) $2 > rule-$n.txt 2>&1 || fail "rule: $(tail -1 rule-$n.txt)"
  say "PARIS4 $n: $(grep "^p4h by\|^TOLD" rule-$n.txt | tr '\n' '|') $(tail -1 rule-$n.txt)"
  tail -1 rule-$n.txt | grep -q "^GO" || { case " $OVER " in *" $n "*) say "passed over, as told" ;; *) say PH2STOPPED; exit 2 ;; esac; }
}
branch() {   # STEP: from its save the trial's own fall of the rate, to the floor in 800 steps, in br/: the unseen scrolls, like against like with the trial's .725; the run itself is not touched. In G
  local n=$1 e=$(($1+U*2/15)); [ -s keep/b-$e.nwc ] || { mkdir -p br; cp keep/s-$n.nwc br/last.nwc; [ ! -s s/skip.txt ] || cp s/skip.txt br/skip.txt
    $B train ${MIX:-mix.lst} br --hold mix.boxes $D --from keep/start.nwc --heads .2 --lr $LR --hide $HIDE --curve .08 --workers ${WK:-8} --steps $e --flat $n --stop $e --save 400 --warmup 300 --ramp ${RAMP:-99} --seed 43 >> br.log 2>&1 || fail "branch: $(tail -2 br.log)"; keep br/last.nwc b-$e; }
  unseen b-$e keep/b-$e.nwc; say "BRANCH $n to $e, the rate down: $(told b-$e)"
}
leg() {   # STEP STAGE LAST: train to there, look, ask the rule (LAST: the look before)
  local n=$1 k=m-$1; reach $n
  [ -s rule-$n.txt ] && tail -1 rule-$n.txt | grep -q "^GO" && return
  unseen m-$n keep/m-$n.nwc; unseen s-$n keep/s-$n.nwc; look $k; worth $k; python3 $M/tools/ph1/floor.py keep/s-$n.nwc 1e-3 400 1e-15 > floor-s-$n.txt
  [ -s reach-$k.txt ] || { $M/out/reach24 keep/$k.nwc $NET 2.4 1024 sites.tsv /root/p4h24/0 reach-$k.tsv > reach.log 2>&1 && python3 $M/tools/ph1/reach24.py table reach-$k.tsv > reach-$k.txt || fail "reach $k: $(tail -2 reach.log)"; }
  python3 $M/tools/ph2/rule.py $n $2 $((U*2)) $3 > rule-$n.txt 2>&1 || fail "rule: $(tail -1 rule-$n.txt)"
  say "LOOK $n: $(grep "^$k " look-$k.txt | tr -s ' ') | $(sed -n 2p level-$k.txt) | $(grep "^0306B, 0343:\|^ink found\|^NOTHING\|^the best mean\|^the save itself\|^reach, \|^p4h by\|^TOLD" rule-$n.txt | tr '\n' ' ') | $(tail -1 rule-$n.txt)"
  [ $n = $STEPS ] || tail -1 rule-$n.txt | grep -q "^GO" || { case " $OVER " in *" $n "*) say "passed over, as told"; return ;; esac; tail -1 rule-$n.txt | grep -q "^ENOUGH" && settle $n; say PH2STOPPED; exit 2; }
}
settle() {   # STEP: no more gain on the unseen scrolls: the rate falls from where it stands to its floor in the next 3,000 steps, one more look, the end (first24's rate hangs on step, --flat and --steps alone)
  local n=$1 a=$(($1-FLAT)) b=$((STEPS-$1)); FLAT=$((n-(a>0?a:0)*(U/2)/b)) STEPS=$((n+U/2)); say "SETTLES: the rate falls to its floor by step $STEPS"; leg $STEPS 4 $n; finish
}
finish() {   # the saves within 3,000 steps of the best look (the means' figures): the best of all, means and saves, is the one to take
  local b n k; b=$(python3 $M/tools/ph1/unseen.py --of 0306B,0343 $(ls unseen/m-[0-9]*.bin | grep -v cut) | grep MEAN | sort -k3,3 -r | head -1 | sed 's/^[^ ]*m-\([0-9]*\)\.bin.*/\1/'); say "the best look: $b"
  for f in avg/s-*.nwc; do [ -e $f ] || continue; k=$(basename $f .nwc); n=${k#s-}; [ $n -ge $((b-U/2)) ] && [ $n -le $((b+U/2)) ] || continue; unseen s-$n $f; done
  python3 $M/tools/ph1/unseen.py --of 0306B,0343 $(ls unseen/[sm]-[0-9]*.bin | grep -v cut | sort -t- -k2 -n) > saves.txt; grep MEAN saves.txt | sort -k3,3 -r | head -4; say PH2DONE; exit 0
}
glance $((U/2)); leg $U 1 0
if grep -q "^WAIT" rule-$U.txt; then n9=$((U*3/2)); glance $n9; paris $n9 $U
  if awk "BEGIN {exit !($G >= ${BAR:-.725})}"; then say "at $n9 the mean of the weights has reached ${BAR:-.725}: on"
  else branch $n9; if awk "BEGIN {exit !($G > ${BAR:-.725}+${GAIN:-.006})}"; then say "the branch beats the trial's: the run goes on from $n9"; else case " $OVER " in *" $n9 "*) say "passed over, as told" ;; *) say "PH2STOPPED: with the rate down the unseen scrolls read $G at $n9, not over the trial's by ${GAIN:-.006}"; exit 2 ;; esac; fi; fi; fi
leg $((U*2)) 2 $U; leg $((U*3)) 2 $((U*2)); leg $((U*4)) 3 $((U*3)); leg $((U*5)) 4 $((U*4))
case "${LONG:-$(grep -c "^LONGER" rule-$((U*5)).txt)}" in 0) ;; *) STEPS=$((U*15/2)) FLAT=$((U*6)) LR=5e-4; say "LONGER: to $STEPS, at half the rate to $FLAT"; leg $((U*6)) 3 $((U*5)); leg $STEPS 4 $((U*6)) ;; esac
finish
