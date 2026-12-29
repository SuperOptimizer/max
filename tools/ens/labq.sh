#!/bin/bash
# labq.sh LANE JOBS SET.SCAN...: the big run's label volumes, a set as soon as its sheets (/root/sh/ensb/SET.in) and its scan's chunks (fetch.py's line in fb-*.log) are there -> /root/lab/big. The files between go once a set is through
echo 1000 > /proc/self/oom_score_adj; ulimit -v 9000000   # (8.6 GB of addresses a job, and the first to go if memory runs out: never the trainer)
export MEMFREE=${MEMFREE:-32} W=/root/sh/ens3c O=/root/lab/big R=/root/sh/rawb JOBS=$2; lane=$1; shift 2; mkdir -p $W $O $R /root/sh/one
for x in "$@"; do i=${x##*.}; [ -s $O/ens-$x.txt ] && continue
  until [ -e /root/sh/ensb/$x.in ] && grep -qE "$i.*(chunks hold scan|nothing to fetch)" /root/ph2/fb-*.log; do sleep 3; done; ls -d /root/scans/$i-2.*.zarr > /dev/null 2>&1 && until grep -q L2DONE /root/ph2/l2-big.log; do sleep 3; done
  d=/root/sh/one/$x; mkdir -p $d; ln -sfn /root/sh/ensb/$x $d/$x; echo "$(date -u +%H:%M:%S) $x"; nice -n 15 python3 /root/sh/ens3.py $d $W $JOBS
  bash /root/sh/lab.sh $x; [ -s $O/ens-$x.txt ] && [ ! -e $R/ens-$x.lock ] && rm -rf $R/ens-$x.zarr $R/ens-$x-c8.zarr $R/ens-$x-a.zarr $R/ens-$x-a-c8.zarr; echo "$(date -u +%H:%M:%S) $x END"
done; echo "LANEDONE $lane"
