#!/bin/sh
# stackfollow.sh ID JOB BOXES: brings a stack's maps home as they are read (links only through pipes); ends when all boxes are here
cd ~/inkgen/atlas; D=strips/${1:?}; J=${2:?}; N=${3:?}; Y=venv/Scripts/python.exe
for k in $(seq 1 400); do
  if [ -s ~/win/spot/jobs/$J/done.tsv ]; then $Y strips/joblinks.py $J $D 2>/dev/null | $Y strips/getspot.py $D --maps >> $D/fetch.log 2>&1; n=$(ls $D/look | grep -vc '\.new$'); [ "$n" -ge "$N" ] && { echo "ALL HERE $1 $n boxes $(date -u +%H:%M)"; exit 0; }; fi
  sleep 90
done; echo "NOT WHOLE $1: $n of $N"; exit 1
