# go.sh SCROLL K0 [ONE]: the tiles and votes of a scroll by whole9.py's plan from slab K0 outwards (ONE: that slab alone, with what its vote needs); grit beside it
S=$1; export K0=$2 ONE=$3; [ -e /root/$S/max ] || python3 /root/pkg/adapt.py $S || exit 1; cd /root/$S; . /root/env.sh; rm -f -- w/STOP w/STOPG
pgrep -f "gritwatch.py $S" > /dev/null || nohup nice python3 max/tools/bench/p3/gritwatch.py $S > logs/grit.log 2>&1 < /dev/null &
python3 -u max/tools/bench/p3/whole9.py plan > logs/go.log 2>&1; echo "go rc $?" >> logs/go.log
