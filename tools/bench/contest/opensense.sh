# opensense.sh SCROLL S KS..: opencut.py on slabs of a scroll, three at a time
S=$1; s=$2; shift 2; cd /root/$S; . /root/env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore UW_THREADS=4; mkdir -p Jo logs
one() { k=$1; [ -s logs/open-$k.txt ] && return; nice python3 /root/pkg/opencut.py cut $k Jw Jo $s > logs/opencut$k.log 2>&1 && nice bin/uwk solve Jo/$k.g Jo/$k.n --slot Jw/$k.s --sect 128,32,8 --all 0 > logs/opens$k.log 2>&1 && nice python3 /root/pkg/opencut.py read $k Jw Jo $s > logs/open-$k.part 2>> logs/opens$k.log && mv logs/open-$k.part logs/open-$k.txt; rm -f -- Jo/$k.*; }
n=0; for k in "$@"; do one $k & n=$((n+1)); [ $((n % 3)) = 0 ] && wait; done; wait; echo "$S OPEN ENDS"
