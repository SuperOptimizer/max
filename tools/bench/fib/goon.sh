#!/bin/bash
# goon.sh HHMM: train.sh's second half after a stop at half, on the same machine: the training from its last save to WANT, then the lines: the old net's on PHerc0358 (what is left), the new net's there, the two nets joined there (fresh.py MIX, the places' masks in mask/), then PHerc1447 for old and new. LANES as in train.sh
cd /root; END=${1:-9999}; T=/root/tree/tools/bench/fib; P=/root/v/bin/python; . env.sh; export NWC_MCC NWC_CACHE=/root/cache NWC_TUNE=0 NWC_SEARCH=0 NWC_PREC=auto VCBOX=/root/tree/out/vcbox; F=/root/tree/out/fibre; CK0=/root/afv2/checkpoint_final.pth; mkdir -p new-lock mix-lock
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a run.txt; }
lanes() { export TAG=$1 CK=$2 JOIN=loose FIBRE_BATCH=2; for i in $(seq ${LANES:-8}); do for f in $(ls fp/$3-*.json); do p=$(basename $f .json); [ "$(date -u +%H%M)" -ge $END ] && break; mkdir ${1}lock/$p 2>/dev/null || continue; $P $T/fresh.py $f >> fresh.txt 2>&1 || $P $T/fresh.py $f >> fresh.txt 2>&1; done & sleep 2; done; wait; say "lines done: ${1:-old} $3"; }
$F train $CK0 tb/list tr --steps $(cat WANT) --val 1000 --save 1000 >> train.txt 2>&1 || { say "TRAINING FAILED"; exit 1; }; say "trained: $(grep '^judge' train.txt | tail -1)"
touch ready; while pgrep -f "[f]ib/fresh.py" > /dev/null; do sleep 3; done   # (the lanes of train.sh finish the places they have)
( lanes "" $CK0 t ); ( KEEP=/root/keep lanes new- /root/tr/last.nwc t ); until [ -e mask/ready ]; do sleep 5; done; ( KEEP=/root/keep MIX=$CK0 lanes mix- /root/tr/last.nwc t ); ( lanes "" $CK0 u ); ( lanes new- /root/tr/last.nwc u ); say END
