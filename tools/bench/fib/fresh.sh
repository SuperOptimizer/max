#!/bin/bash
# fresh.sh [HHMM]: gaps of new strips on their own scans (docs/fibre.md, section 8). SETS="f:9.362:700,105000 k:8.64:700,107000": name, voxel in um, columns; gapplaces.py's files of each in /root (NAME-places, -more, -gaps, -strip). Every place read, traced, joined, LANES (9; 4 GB of memory each, and /dev/shm) at a time, none begun after HHMM UTC; then the bundles by the easier reading and the old rule, joined and as traced: at the places' own gaps, at the others in the boxes, at 20 a place cut into known ground
cd /root; END=${1:-9999}; T=tree/tools/bench/fib; P=v/bin/python; mkdir -p fp lock jv; touch card.lock
for s in $SETS; do n=${s%%:*}; [ -f fp/$n-000.json ] || $P -c "import json,sys;[json.dump(p,open('fp/'+p['name']+'.json','w')) for p in json.load(open(sys.argv[1]+'-places.json'))]" $n; done
$P $T/shards.py vct $(for s in $SETS; do echo ${s%%:*}-places.json; done) > shards.txt 2>&1 &
lane() { for s in $SETS; do for f in fp/${s%%:*}-*.json; do p=$(basename $f .json); [ "$(date -u +%H%M)" -ge $END ] && return; mkdir lock/$p 2>/dev/null || continue; $P $T/fresh.py $f >> fresh.txt 2>&1 || $P $T/fresh.py $f >> fresh.txt 2>&1; done; done; }
for i in $(seq ${LANES:-9}); do lane & sleep 3; done; wait; echo LINES DONE >> fresh.txt
judge() { n=$1; export UM=$2 COLS=$3
    $P -c "import json,os,sys;n=sys.argv[1];d=lambda p:os.path.exists('done-'+p['name']);[json.dump([p for p in json.load(open(n+a)) if d(p) and not (b=='o' and p['own'])],open(f'jv/p-{n}-{b}.json','w')) for a,b in (('-places.json','p'),('-more.json','o'))]" $n
    for s in loose traced; do L="jv/loose/{}.npz"; [ $s = traced ] && L="out/{}.npz"; for r in "read 6 lines 3" ""; do for m in own others cut; do q=p; c=""; [ $m = others ] && q=o; [ $m = cut ] && c="cut 20"; o=jv/$n-$s-${r// /}-$m; { echo "$n;$s;${r:-five lines, 1 mm};$m"; $P $T/realgap.py $n-strip.xz $n-gaps.json "$L" $o.json places jv/p-$n-$q.json cols $COLS $r $c 2>&1 | grep -E "gaps,|spoken|one line|rim to rim|lines across|Error|no gaps"; } > $o.txt & done; done; done; wait
    for s in loose traced; do for r in read6lines3 ""; do cat jv/$n-$s-$r-own.txt jv/$n-$s-$r-others.txt jv/$n-$s-$r-cut.txt; done; done
    $P $T/joincheck.py $n-strip.xz $n-gaps.json jv/loose/$n-*.npz; }
for s in $SETS; do IFS=: read n u c <<< "$s"; judge $n $u $c > judged-$n.txt 2>&1 & done; wait; echo END >> fresh.txt
