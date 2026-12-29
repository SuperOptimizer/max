#!/bin/bash
# run.sh STAGE: on the machine, after setup.sh. ready: all sources prepared, the gate (gate.py: how far the surfaces lie from their sheets, Paris 4's fit against checked data; a source that fails stays out), the judge's boxes fetched, 16 boxes to score on | a | b | c: the stages of docs/unroll.md | judge SIDE NAME
# MIX=LIST MS=.3: that share of the crops comes from drawn boxes (synth's fullrun/lists.sh and tools/coarse.py, a line each, packed); they stay where they are, beside the stream
# w END LEG ..: the wide stage (below)
# add SOURCE ..: measured and joined while the net trains | join: the stream anew with what the gate's file names
# A stage starts its own stream; the stream before it is stopped first
. /root/env.sh; W=/root/max/tools/wind; P=$PYTHON; cd $W; mkdir -p $D/log /data/net; say() { echo "$(date -u +%T) $*" | tee -a $D/log/run; }
SEEN="--scanner ${SC:-.7} --scale .85,1.2"   # every window stretched or shrunk, seven of ten crops as another scanner would see them (noise, blur, halos, grey curve)
flow() { stopflow; $P check.py $D > $D/log/check 2>&1 || { say "FORBIDDEN GROUND: check.py fails"; exit 3; }; rm -rf "$BOXES"; mkdir -p "$BOXES"; echo "$@" > $D/stream.args; nohup $P stream.py $D $BOXES --only "$IN" "$@" > $D/log/stream 2>&1 & echo $! > $D/stream.pid; }
stopflow() { [ -s $D/stream.pid ] && pkill -P "$(cat $D/stream.pid)" 2> /dev/null; [ -s $D/stream.pid ] && kill "$(cat $D/stream.pid)" 2> /dev/null; rm -f $D/stream.pid; sleep 1; }
net() { local to=$1 from=$2; shift 2; [ -n "$IN" ] || { say "no net: the gate has not been passed"; stopflow; return 3; }; pgrep -f "[b]ignet train .* /data/net/$to " > /dev/null && { say "a net already learns in /data/net/$to"; return 4; }; mkdir -p /data/net/$to; [ -z "$from" ] || [ -e /data/net/$to/last.nwc ] || cp /data/net/$from/last.nwc /data/net/$to/; NWC_STORE_BF16=40 $SYNTH/out/bignet train $BOXES /data/net/$to --cell 4 --real 1 --forbidden /root/max/data/forbidden.tsv --steps 42000 --lr 4e-4 --warmup 200 --seed 1 --watch 100 --flat .95 --flat-steps 500 --val $D/val.txt --val-n ${VN:-16} --each 1 --val-every ${VE:-1000} --save 500 ${MIX:+--mix $MIX --mixs ${MS:-.3}} "$@" > $D/log/net-$to 2>&1; e=$?; say "stage $to ended, exit $e"; return $e; }
judge() { $P judge.py read $D/judge /data/net/$2/net.nwc --side $1 --name $2 2>&1 | tee $D/log/judge-$2-$1${WAYS:+-vct}; }
IN=$([ -s $D/gate.json ] && $P -c "import json; g = json.load(open('$D/gate.json')); print(','.join(g['passed']) if g['go'] else '')")   # the sources that passed the gate; no others are drawn from
case $1 in
ready)
  # one source at a time: a large one uses all processors anyway
  (mkdir -p $D/judge; $P judge.py fetch $D/judge > $D/log/judge-fetch 2>&1) &
  for s in ${SOURCES:-s0139c s0172 s1667 p4 s0139 s0814 s0814c s0500 p3}; do [ -e $D/$s/meta.json ] || $P prep.py $s $D > $D/log/prep-$s 2>&1 || say "prep $s FAILED: $(tail -1 $D/log/prep-$s)"; say "$(tail -1 $D/log/prep-$s)"; done; wait
  for s in s0139c s0814c; do [ ! -e $D/$s/meta.json ] || $P shift.py $s $D > $D/log/shift-$s 2>&1 || { say "shift $s FAILED: $(tail -1 $D/log/shift-$s)"; exit 3; }; done
  $P gate.py $D $(ls $D/*/meta.json | xargs -n1 dirname | xargs -n1 basename) > $D/log/gate 2>&1; e=$?; cat $D/log/gate; say "$(tail -1 $D/log/gate)"; [ $e = 0 ] || exit 3; mv $D/drawn.tsv $D/drawn-gate.tsv
  IN=$($P -c "import json; print(','.join(json.load(open('$D/gate.json'))['passed']))"); $P stream.py $D $D/val --only "$IN" --n 1024 --workers 8 --count 16 --fixed 1 --seed 777 --conns 8 > $D/log/val 2>&1; ls -d $D/val/* > $D/val.txt; say "READY, $(wc -l < $D/val.txt) boxes to score on" ;;
a) flow --n 512 --workers ${WK:-32} --cap 128 --conns 8; net a "" --side 256 --batch 32 --until ${TO:-6000} --serve 12 --slots 16 --hotr 154,400 --uses 4 --least 32 --workers 10 && judge 256 a ;;
b) flow --n 1024 --workers ${WK:-24} --cap ${CAP:-24} --conns 12; net b a --side 512 --batch 8 --until ${TO:-18000} --serve ${SV:-8} --slots 12 $SEEN --uses 6 --least 12 --workers 16 && judge 512 b && WAYS=ways-vct.npz judge 512 b ;;
d) flow --n 1024 --workers ${WK:-24} --cap ${CAP:-24} --conns 12; net ${TN:-d} ${FN:-b} --side 512 --batch 8 --until ${TO:-30000} --serve ${SV:-8} --slots 12 $SEEN --uses 6 --least 12 --workers 16 && judge 512 ${TN:-d} && WAYS=ways-vct.npz judge 512 ${TN:-d} ;;   # b's net goes on with more scrolls and drawn boxes
w)   # w END LEG ..: the wide stage, from FN's weights at step S0: many boxes of v3's (V3DIRS; V3OLD: a list made before), made while it runs, so the list is written anew for each leg and the net goes on from its own last save. Its rate has a curve of its own, from LR to a hundredth of it. Judged beside it (judgew.sh), so the card never waits
  shift; END=$1; shift; flow --n 1024 --workers ${WK:-24} --cap ${CAP:-24} --conns 12; mkdir -p /data/net/w; [ -e /data/net/w/last.nwc ] || cp ${FN:?weights} /data/net/w/last.nwc
  (cd /data/net/w; n0=""; while sleep 4; do n=$(stat -c %Y net.nwc 2> /dev/null); [ "$n" = "$n0" ] && continue; sleep 6; k=$(grep -h "^step" $D/log/net-w | tail -n 1 | sed 's/^step \([0-9]*\) .*/\1/'); k=$(( (k + 200) / 500 * 500 )); ln -f net.nwc s-$k.nwc; n0=$n; ls s-*.nwc | sort -t- -k2 -n | head -n -${SAVES:-8} | xargs -r rm -f --; done) & SV_=$!   # its last saves, for their mean
  for t in "$@"; do $P v3box.py list ${V3DIRS:?} > $D/v3w.txt 2> $D/log/v3w-list || { say "no list of boxes"; break; }; [ -z "$V3OLD" ] || cat $V3OLD >> $D/v3w.txt; say "to $t with $(cat $D/log/v3w-list)"; MIX=$D/v3w.txt${MORE:+,$MORE}; MS=${MS:-.5}; net w "" --side 512 --batch 8 --steps $END --until $t --lr ${LR:-2e-4} --warmup 200 --fall ${S0:?},.01 --serve ${SV:-12} --slots 12 $SEEN --uses 4 --least 12 --workers ${LW:-22} || { say "leg $t stopped"; break; }; cat $D/log/net-w >> $D/log/net-w-all; done; kill $SV_ ;;
c) flow --n 1024 --workers ${WK:-24} --cap 32 --conns 12; net c b --side 1024 --batch 1 --until ${TO:-42000} --serve 12 --slots 6 $SEEN --hotr 154,1500 --uses 1 --least 12 --workers 10 && judge 1024 c ;;
judge) judge $2 $3 ;;
q8)   # what the volcomp copy (q 8) costs, once: the boxes to score on again, the same places from the lossless copy, and one net on both
  mv $D/held.tsv $D/held.keep; $P stream.py $D $D/val-s3 --only "$IN" --n 1024 --workers 8 --count 16 --fixed 1 --seed 777 --pack s3 > $D/log/val-s3 2>&1; mv $D/held.keep $D/held.tsv; ls -d $D/val-s3/* > $D/val-s3.txt; for l in val val-s3; do $SYNTH/out/bignet check /data/net/$2/net.nwc $D/$l.txt --side $3 --real 1 --val-n 16 2>&1 | tee $D/log/q8-$l; done ;;
add)   # SOURCE ..: prepared since; it is measured beside the running training (its own shared memory) and joins the stream if it passes. The net is not touched
  shift; SHM=/dev/shm/wind-gate $P gate.py $D "$@" --add > $D/log/gate-$1 2>&1; say "$(tail -1 $D/log/gate-$1)"; bash $W/run.sh join ;;
join)   # the running stream begins again with the sources that are in the gate's file now; the boxes made stay
  [ -s $D/stream.pid ] || { say "no stream runs"; exit 1; }; $P check.py $D > $D/log/check 2>&1 || { say "FORBIDDEN GROUND: check.py fails"; exit 3; }
  pkill -P "$(cat $D/stream.pid)"; kill "$(cat $D/stream.pid)" 2> /dev/null; sleep 1; nohup $P stream.py $D $BOXES --only "$IN" $(cat $D/stream.args) --seed $(date +%s) >> $D/log/stream 2>&1 & echo $! > $D/stream.pid; say "the stream goes on with $IN" ;;
halt)   # the net NAME ends just after its next save, its stream too
  n0=$(stat -c %Y /data/net/$2/last.nwc); until [ "$(stat -c %Y /data/net/$2/last.nwc)" != "$n0" ]; do sleep 1; done; sleep 8; pkill -TERM -f "[b]ignet train .* /data/net/$2 "; stopflow; say "halted $2 at $(grep -h "^step" $D/log/net-$2 | tail -n 1 | cut -c1-12)" ;;
stop) stopflow ;;
esac
