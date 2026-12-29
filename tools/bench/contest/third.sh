# third.sh S LO HI UM LOWERVOTES THIRDVOTES: the third's public votes come, then, when 95000 MB are free, wholenew.sh
S=$1; W=PHerc$S/representations/predictions/windings; cd /root; . env.sh; t() { echo "$(date -u +%T) $S $*"; }
[ -e votes/$S-RESERVED/.whole ] || { python3 -I pkg/getvotes.py $S-RESERVED $W/$6 16 | tail -n 1 | grep "VOTES THERE" || { t "THIRD NOT GOT: FAILED"; exit 1; }; touch votes/$S-RESERVED/.whole; }
t "waits for 95000 MB"; while [ $(df -m /root | tail -1 | awk '{print $4}') -lt 95000 ]; do sleep 20; done; t "begins, $(df -m /root | tail -1 | awk '{print $4}') MB free"
bash pkg/wholenew.sh $S $2 $3 $4 $W/$5 > logs/wholenew-$S.log 2>&1; tail -n 1 logs/wholenew-$S.log | cut -c1-200; t "THIRD ENDS"
