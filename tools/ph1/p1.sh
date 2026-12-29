#!/bin/bash
# p1.sh gate | S2=steps FLAT=step LOOKS="n n .." p1.sh: phase 1: Paris 4 at 2.4 um, target the whole-scroll ink map. Windows of 512^3 to step 6,000, the gate; then 1024^3, its rate falling from FLAT on, with a look at the
# held-out p4h boxes at each of LOOKS (about 1 h, 3 h, 6 h, FLAT, the end). Goes on where it stopped: a part whose keep/ file exists is not run again. docs/ink3d.md has the rule
cd /root/ph1; . /root/env.sh; export NWC_CACHE=/root/t1/cache NWC_STORE_BF16=0.1; mkdir -p keep
NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384; B=/root/ph/out/first24; T=/root/ph/tools/ph1
D="--ct /root/ph1/ct/0 --ink /root/ph1/ink/0 --hold /root/lab/data/holdout-p4.tsv --degrade /root/degrade9.bin --workers 14 --val val.lst --net24 $NET --out 2.4 --heads .2 --lr 1e-3"
say() { echo "$(date -u +%H:%M) $*"; }
fail() { say "PH1FAILED $*"; exit 1; }
keep() { cp "$1" keep/$2.t && cmp "$1" keep/$2.t && mv keep/$2.t keep/$2.nwc && (cd keep && md5sum $2.nwc > $2.md5) && python3 /root/ph/tools/ckcheck.py keep/$2.nwc | tail -1 | grep -q WHOLE || fail "the save $2 is not whole"; }
look() {   # the score, false ink, and whether every layer still moves
  bash ev.sh $1 keep/$1.nwc $NET > look-$1.txt 2>&1 || fail "look $1: $(tail -2 look-$1.txt)"
  python3 $T/floor.py keep/$1.nwc 1e-3 400 1e-15 > floor-$1.txt; say "LOOK $1: $(grep "^$1 " look-$1.txt | tr -s ' ') | $(tail -1 floor-$1.txt | cut -c1-120) | $(grep '^sizes' floor-$1.txt)"
}
if [ ! -s keep/s1.nwc ]; then
  say "windows of 512^3"; $B train train.lst s1 $D --p 512 --steps 40000 --flat 40000 --stop 6000 --save 500 --valn 8 --valevery 1000 --warmup 300 --seed 41 >> s1.log 2>&1 || fail "s1: $(tail -2 s1.log)"
  keep s1/last.nwc s1
fi
[ -s look-s1.txt ] || look s1
awk '$1=="s1"&&$2>=.70{ok=1} END{exit !ok}' look-s1.txt || fail "the gate: p4h under .70 after the first part"
tail -1 s1/val.tsv | awk '{exit !($2<=1.0625)}' || fail "the gate: held-out loss $(tail -1 s1/val.tsv | cut -f2), not .10 under the best single value everywhere"
tail -1 floor-s1.txt | grep -q MOVES || fail "the gate: $(tail -1 floor-s1.txt)"
[ "$1" = gate ] && { say GATEPASSED; exit; }
for n in $LOOKS; do
  [ -s keep/s2-$n.nwc ] && continue
  say "windows of 1024^3 to step $n"
  $B train train.lst s2 $D --from keep/s1.nwc --p 1024 --steps $S2 --flat $FLAT --stop $n --save 500 --valn 4 --valevery 1500 --warmup 200 --seed 42 >> s2.log 2>&1 || fail "s2: $(tail -2 s2.log)"
  keep s2/last.nwc s2-$n; look s2-$n; say "held out: $(tail -1 s2/val.tsv)"
done
say PH1DONE
