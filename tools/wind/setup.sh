#!/bin/bash
# setup.sh SYNTHREV NWCREV: on a fresh rented machine, as root. Before it: mcc-linux.tzst in /root and max's tools/wind, tools/atlas/ct.py, tools/bench/p3/vcbox.c, tools/forbid.py, data/forbidden.tsv, data/reserved.tsv and data/judgeboxes.tsv below /root/max. No key or token is needed: all sources are public
set -e; cd /root; t0=$(date +%s); say() { echo "$(date -u +%T) $*"; }; export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > apt.log 2>&1; apt-get install -y -qq --no-install-recommends zstd python3-venv python3-pip git make ca-certificates procps curl >> apt.log 2>&1
[ -d mcc ] || { mkdir mcc.part; zstd -dc mcc-linux.tzst | tar -x -C mcc.part; mv mcc.part/mcc mcc; rmdir mcc.part; }; chmod +x mcc/mcc
[ -x v/bin/python ] || python3 -m venv v; v/bin/pip -q install --no-cache-dir numpy scipy tifffile imagecodecs zstandard pillow &
for r in nwc synth; do [ -d $r ] || git clone -q https://github.com/SuperOptimizer/$r $r; done; git -C synth checkout -q "$1"; git -C nwc checkout -q "$2"; git -C nwc merge-base --is-ancestor 7e84689 HEAD || { echo "this nwc saves the windows with every checkpoint (before 7e84689)"; exit 1; }; (cd nwc; make -j"$(nproc)" MCC=/root/mcc/mcc) > nwc.log 2>&1 || { tail -5 nwc.log; exit 1; }; wait
S=/dev/shm; g=$(df -BG --output=avail $S | tail -1 | tr -dc 0-9); [ "$g" -ge 60 ] || { S=/data/shm; mkdir -p $S; }
cat > env.sh <<Q
export MCCDIR=/root/mcc NWC=/root/nwc SYNTH=/root/synth PYTHON=/root/v/bin/python NWC_MCC=/root/mcc/mcc NWC_CACHE=/root/cache NWC_TUNE=0 NWC_SEARCH=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SHM=$S/wind BOXES=$S/boxes D=/data/wind
Q
. ./env.sh; mkdir -p cache $D $SHM $BOXES; sh max/tools/wind/build.sh > build.log 2>&1; ls -la max/out/vcbox synth/out/bignet synth/out/meshbox; cd max/tools/wind; $PYTHON check.py; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h $S /data | cat; nproc; free -g | sed -n 2p; say "SETUP DONE, $(($(date +%s) - t0)) s"
