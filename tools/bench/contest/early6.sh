# early6.sh S LO HI SENSE NJ: as new3.sh + one.sh, but the work begins with the first slabs that come (feed6.sh writes them into votes/S/home): solves, signs, sense by both figures over all slabs, then the laying; SOLVEONLY=1: no scan is fetched and nothing laid, for a machine without the room (the solves are laid elsewhere)
cd /root; S=$1; LO=$2; HI=$3; Q=$5; H=votes/$S/home; mkdir -p $H; echo $4 > $H/sense
KEEP=/root/votes NOLAY=1 NJ=$Q bash pkg/fromvotes.sh $S $LO $HI > logs/from$S.log 2>&1 & P=$!; until [ -e /root/$S/w/sense ]; do kill -0 $P 2>/dev/null || { echo "$S ADAPT FAILED"; exit 1; }; sleep 5; done; bash pkg/senseall.sh $S $LO $HI 6 > logs/senseall-$S.log 2>&1; wait $P; tail -1 logs/senseall-$S.log
W=$(cat /root/$S/w/sense); python3 pkg/sensebar.py /root/$S/logs $W || { bash pkg/opensense.sh $S $W $(seq $LO $HI) > logs/open-$S.log 2>&1; python3 pkg/sensebar.py /root/$S/logs $W; } || { echo "$S SENSE NOT CLEAR, not laid"; exit 1; }
[ -z "$SOLVEONLY" ] || { echo "$S SOLVED, SENSE DONE, not laid here"; exit 0; }
NJ=$Q bash layone.sh $S $LO $HI
