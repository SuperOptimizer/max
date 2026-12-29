#!/bin/bash
# setup.sh: a rented card made ready for the arms of docs/ink-train.md, "What would make the net draw strokes" (the job ink3d-arms, tools/rent/spot.py). In the job's folder: mcc-linux.tgz, max.tgz (our tree), better/; under /root the bed (strokes-bed.tar) and big-07-light.nwc
set -e; J=$(pwd); C=${CORES:-14}; export DEBIAN_FRONTEND=noninteractive; say() { echo "$(date -u +%H:%M:%S) $*"; }
command -v git > /dev/null && command -v make > /dev/null && [ -d /usr/lib/python3/dist-packages/scipy ] || { apt-get update -qq; apt-get install -y -qq --no-install-recommends git make zstd procps ca-certificates python3-numpy python3-scipy python3-numcodecs python3-pil > /root/apt2.log 2>&1; }
cd /root; [ -d mcc ] || { mkdir mcc.t; tar -C mcc.t -xzf $J/mcc-linux.tgz; if [ -d mcc.t/mcc ]; then mv mcc.t/mcc mcc; else mv mcc.t mcc; fi; }
cmp -s $J/max.tgz maxb/.tgz || { rm -rf maxb; mkdir maxb; tar -C maxb -xzf $J/max.tgz; cp $J/max.tgz maxb/.tgz; }   # (a newer package on a machine at work: our tree anew)
echo 'export NWC_MCC=/root/mcc/mcc NWC_CACHE=/root/cache-b NWC_TUNE=0 NWC_SEARCH=0 NWC_ACT=bf16 SCANS=/root/scans VOLGET=/root/scans' > env.sh; . ./env.sh; mkdir -p cache-b scans
(python3 maxb/tools/ph2/fetch.py $J/grey.tsv 48 > fetch.log 2>&1; tail -n 2 fetch.log) & G=$!
[ -d nwc ] || { git clone -q https://github.com/SuperOptimizer/nwc nwc; git -C nwc checkout -q $(cat $J/NWC); }
(cd nwc && make -j$C MCC=/root/mcc/mcc build/libnwc.a > /root/nwc.log 2>&1); say "nwc $(git -C nwc log -1 --format=%h)"
(cd maxb && MCCDIR=/root/mcc NWC=/root/nwc sh build.sh first24 infer box > /root/max.log 2>&1); ls maxb/out
wait $G; cp $J/pann.npz $J/pann.lst $J/w768.lst $J/w1024.lst $J/quarter.lst /root/arm/; for f in arm.lst quarter.lst w768.lst w1024.lst; do python3 maxb/tools/ph2/havit.py arm/$f | tail -n 1; if [ -s arm/$f.missing/list.tsv ]; then python3 maxb/tools/ph2/fetch.py arm/$f.missing/list.tsv 48 | tail -n 1; python3 maxb/tools/ph2/havit.py arm/$f | tail -n 1; fi; python3 maxb/tools/ph2/near.py arm/$f ph2/run/mix.boxes; done
say "SETUPDONE $(df -h /root | tail -n 1)"
