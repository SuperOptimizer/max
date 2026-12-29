#!/bin/bash
# train.sh [HHMM, no place begun after that]: the damaged-crop test on one rented card (docs/fibre.md, section 10), after setup.sh. In /root: train.json (fibbox.py pick), t-places.json, u-places.json (the test's gaps, u cut to its first 40), atlas.sha256 (of the files as they lay when train.json was made: NAME s00001.parquet ..), WANT (the steps; written after the first 200 have been looked at)
#   boxes: ATLAS' files, the scans' pieces, the net's own answers, packed -> /root/tb; then 200 steps, a wait for WANT, the rest -> /root/tr/last.nwc
#   lines: the old net's over the test's places from the start (LANES), the new net's as soon as it is there, PHerc0358 (t) before PHerc1447 (u) for both -> out, jv and new-out, new-jv; judged at home (realgap.py, slip.py)
# Begun again after the machine was stopped (outbid), it goes on: places cut off are drawn anew, finished ones, the boxes and the first 200 steps are kept, and the training goes on from its last save.
cd /root; END=${1:-9999}; T=/root/tree/tools/bench/fib; P=/root/v/bin/python; . env.sh; export NWC_MCC NWC_CACHE=/root/cache NWC_TUNE=0 NWC_SEARCH=0 NWC_PREC=auto VCBOX=/root/tree/out/vcbox; F=/root/tree/out/fibre; CK0=/root/afv2/checkpoint_final.pth; mkdir -p tb tr fp lock new-lock; touch card.lock
exec 9> run.lock; flock -n 9 || { echo "already running"; exit 1; }
for g in '' new-; do for d in ${g}lock/*; do n=${d##*/}; [ -d $d ] && [ ! -e ${g}done-$n ] && rmdir $d; done; done; rm -f ready
A=https://huggingface.co/datasets/Qualzz20/ATLAS-30K/resolve/b1761069bea4b9aa3fe8f788c8417e5dd18b7fed/surfaces
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a run.txt; }
$P -c "import json;[json.dump(p,open('fp/'+p['name']+'.json','w')) for f in ('t','u') for p in json.load(open(f+'-places.json'))]"
$P $T/shards.py vct t-places.json u-places.json > shards.txt 2>&1 &
lanes() { # TAG CK SETS [FILE: no place begun once it is there]
  export TAG=$1 CK=$2 JOIN=loose FIBRE_BATCH=2; for i in $(seq ${LANES:-8}); do for f in $(for x in $3; do ls fp/$x-*.json; done); do p=$(basename $f .json); [ -n "$4" ] && [ -e "$4" ] && break; [ "$(date -u +%H%M)" -ge $END ] && break; mkdir ${1}lock/$p 2>/dev/null || continue; $P $T/fresh.py $f >> fresh.txt 2>&1 || $P $T/fresh.py $f >> fresh.txt 2>&1; done & sleep 2; done; wait; say "lines done: ${1:-old} $3"; }
half() { # STEP PID: at half the training, what the held-back crops say (docs/fibres.md, the rule): found less added in damaged zones, the last two readings' mean, .05 and more above the untaught net's, or the training ends
  until grep -q "^judge	$1	" tr/train.tsv 2>/dev/null; do kill -0 $2 2>/dev/null || return; sleep 5; done
  h=$(awk -F'\t' -v h=$1 '$1=="judge"{v=$3-$4; if($2==0)o=v; if($2==h/1&&!d){d=1;x=((l+v)/2-o>=.05)?"goes on":"NOTHING"; print x,"found less added",(l+v)/2,"untaught",o} l=v}' tr/train.tsv); say "half: $h"; case $h in "goes on"*) ;; *) kill $2;; esac; }
boxes() {
  mkdir -p atlas; for n in $($P -c "import json;print(*sorted({j['patch'][0] for j in json.load(open('train.json'))}))"); do i=${n#s}; [ -s atlas/$n ] || curl -sSfL --retry 8 -o atlas/$n "$A/train-${i%.parquet}-of-00059.parquet"; (cd atlas && grep " .$n\$" ../atlas.sha256 | sha256sum -c --quiet) || return 1; done
  $P $T/fibbox.py ct train.json tb --threads 48 > ct.txt 2>&1 && $P $T/fibbox.py cut train.json tb && say "boxes cut" && flock card.lock $F many $CK0 tb/run.txt 192 192 192 > teach.txt 2>&1 && $P $T/fibbox.py pack train.json tb tb/list --shards atlas > pack.txt 2>&1; tail -1 pack.txt >> run.txt; }
( lanes "" $CK0 t; lanes "" $CK0 u ready ) & O=$!   # PHerc0358 decides, so both nets draw it first; the old net goes on with PHerc1447 only until the new one is there
[ -e boxes.ok ] || { boxes && [ -s tb/list ] && touch boxes.ok; } || { say "BOXES FAILED"; exit 1; }
[ -e first.ok ] || { $F train $CK0 tb/list tr --steps 200 --val 200 --save 200 > train200.txt 2>&1 && touch first.ok; say "200 steps: $(tail -1 train200.txt)"; }
until [ -s WANT ]; do sleep 5; done; N=$(cat WANT); [ -e began ] || { rm -r tr; touch began; }; $F train $CK0 tb/list tr --steps $N --val 1000 --save 1000 >> train.txt 2>&1 & X=$!; [ -e half.ok ] || { half $((N/2)) $X; touch half.ok; }; wait $X || { say "TRAINING FAILED"; exit 1; }; say "trained: $(tail -2 train.txt | tr '\n' ' ')"
touch ready; wait $O; ( lanes new- /root/tr/last.nwc t ); ( lanes "" $CK0 u ); ( lanes new- /root/tr/last.nwc u ); say END
