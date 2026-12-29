#!/bin/sh
# lay.sh ID ADDRESS STOP [RANK]: a strip that has just been laid to a running ink list, in one command: go.sh (plan, holes for the held-out ground, box files on ash2txt), job.py (the rented job, added to the queue with its stop) and the follower that brings maps and draws pictures. Nothing goes public but box files: the pictures wait for strips/ID/GO, the maps for remote.py after it. 1218 and 0211: by hand
cd ~/inkgen/atlas; N=p${1:?}ink; case $1 in *R) N=r${1%R}ink;; esac; N=$(echo $N | tr A-Z a-z)   # spot.py takes small letters only
b=$(echo $1 | sed -E 's/v[0-9]+(R?)$/\1/'); if [ "$b" != "$1" ] && [ -s strips/$b/sent.txt ]; then echo "NOT INKED AGAIN: $b has its ink, on the earlier surface (29 December 2026: no second ink on repaired strips)"; exit 0; fi
S=4; [ -s strips/$1/STOP ] && S=$(cat strips/$1/STOP); set -- "$1" "$2" "$S" $4   # (another sum: a file STOP)
if [ -z "$LAYLOCK" ]; then   # one strip at a time: planning takes some GB of memory. The follower starts out here: inside, it would hold the lock until the last box is read, and the next strip would wait
  export LAYLOCK=1; ~/win/mcc/bin/flock.exe strips/lay.lock sh strips/lay.sh "$@" || exit 1
  (PYTHONIOENCODING=utf8 OPENBLAS_NUM_THREADS=1 nohup nice venv/Scripts/python.exe -u ~/max-wt/atlas/tools/atlas/way/way.py follow $1 $N >> strips/$1/follow.log 2>&1 < /dev/null &); echo "RUNNING: $N"; exit 0; fi
case ${1:?} in *1218*|*0211*) echo "by hand"; exit 1;; esac
sh strips/go.sh $1 ${2:?} ${3:?}; grep -q "LISTED" strips/$1/in.log || { echo "NOT LISTED: strips/$1/in.log"; exit 1; }
venv/Scripts/python.exe strips/job.py $1 $3 $4 go || exit 1
echo $N > strips/$1/AUTO   # autoup.py sends its boxes once GO is there
echo ALWAYS > strips/$1/GO   # contest scroll or not, everything goes up as it is read (28 December 2026)
exit 0
