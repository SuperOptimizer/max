#!/bin/bash
# add24.sh: the merged cube program, and the 2.4 um judge's making beside the reading: if memory runs out, it goes first
cd /root/spot/job; J=$PWD; mkdir -p /root/spot/hold /root/spot/keep; ln -sfn $J/c24 /root/build/c24; (cd c24 && MCCDIR=$J/mcc NWC=/root/build/nwc sh build.sh cube) || echo "the cube program was not built"
cp forbidden-new.tsv v/max/data/forbidden.tsv; cp reserved-new.tsv v/max/data/reserved.tsv
nohup setsid bash -c "echo 1000 > /proc/self/oom_score_adj; for i in 1 2 3; do bash fib24/fib24.sh && bash fib24/judge24.sh && break; sleep 30; done" > /root/fib24.log 2>&1 < /dev/null &
