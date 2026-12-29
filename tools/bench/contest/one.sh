# one.sh SCROLL LO N SENSE NJ [K:SENSE ..]: votes there -> solves (NOLAY), the sense from all slabs (senseall.sh), the laying only when the sense as read stands by 3 errors
cd /root; S=$1; LO=$2; N=$3; H=votes/$S/home; Q=$5; until [ $(ls $H/*.here 2>/dev/null | wc -l) = $N ]; do sleep 10; done; echo "$(date -u +%T) $S votes there"
echo $4 > $H/sense; shift 5; for k in "$@"; do echo ${k#*:} > $H/${k%:*}.sense; done; ls $H/*.sense
KEEP=/root/votes NOLAY=1 NJ=$Q bash pkg/fromvotes.sh $S $LO 0 > logs/from$S.log 2>&1 & P=$!; until [ -e /root/$S/w/sense ]; do sleep 5; done; bash pkg/senseall.sh $S $LO 0 6 > logs/senseall-$S.log 2>&1; wait $P; tail -1 logs/senseall-$S.log
python3 - /root/$S/logs/senseall.txt <<"P" || { echo "$S SENSE NOT CLEAR, not laid"; exit 1; }
import re, sys; l = open(sys.argv[1]).read().strip().split("\n")[-1]; m = re.search(r"as read .* by ([\d.]+) errors", l); sys.exit(0 if m and float(m[1]) > 3 else 1)
P
NJ=$Q bash layone.sh $S $LO
