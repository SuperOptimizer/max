#!/bin/bash
# fillbig.sh JOBS: after E's volumes: the big run's own, each as soon as it is there
cd /root/sh; until grep -q FILLDONE /root/lab/fill/all.log; do sleep 3; done; n=0
while :; do left=0; for f in /root/sh/ensb/*.in; do x=$(basename $f .in); [ -s /root/lab/bigf/ens-$x.txt ] && continue; left=$((left+1)); [ -s /root/lab/big/ens-$x.txt ] && nice -n 6 bash fillall.sh /root/sh/ens3c /root/lab/big /root/lab/bigf $1 $x | grep -v FILLDONE; done; [ $left = 0 ] && break; sleep 5; done; echo BIGFILLDONE
