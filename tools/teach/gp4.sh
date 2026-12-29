#!/bin/bash
# gp4.sh (in /root/gp, after gp3.sh): each of the winners' other segments as a set of its own, joined so that a voxel two versions name differently is unknown; then held-out boxes and known labels out
. /root/env.sh; export PYTHONPATH=/root/lp MAX_BOX=/root/lab/out/box OMP_NUM_THREADS=1; mkdir -p per; P="nice -n 15 python3 -W ignore"
one(){ s=$1; [ -d per/$s.zarr ] || $P tools/labels3d.py per/$s.zarr 18946,8174,8174 $(ls -d $PWD/g2/$s-*) --jobs 2 > per/$s.txt 2>&1; }
for s in $(ls g2 | cut -d- -f1 | sort -u); do one $s & [ $(jobs -r | wc -l) -ge 9 ] && wait -n; done; wait
$P tools/merge.py set/gp25-full.zarr $(ls -d per/2*.zarr | grep -v c8 | sort -r | sed 's/^/1:/') --jobs 12 > merge25.txt; head -1 merge25.txt
$P tools/boxcut.py set/gp25-full.zarr data/holdout-p4.tsv 2.5 9.6; $P tools/minus.py set/gp25-full.zarr new/all-pherc-p4-gp23.zarr set/gp25.zarr 9.6; echo SET4
