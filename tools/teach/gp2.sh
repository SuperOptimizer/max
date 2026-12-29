#!/bin/bash
# gp2.sh (in /root/gp, after gp.sh): the 2023 letters as voxels, without the held-out boxes and 2.5 mm round them, then without what the organisers' labels say
. /root/env.sh; export PYTHONPATH=/root/lp MAX_BOX=/root/lab/out/box; mkdir -p out; cp -n /root/lab/out/splat /root/lab/out/box out/
until grep -q FACES gp.log; do sleep 5; done
rm -rf set/gp23* ; python3 -W ignore tools/labels3d.py set/gp23-full.zarr 18946,8174,8174 $(ls -d $PWD/g/*) --jobs 24 > splat.txt 2>&1; tail -2 splat.txt
python3 tools/boxcut.py set/gp23-full.zarr data/holdout-p4.tsv 2.5 9.6; python3 tools/minus.py set/gp23-full.zarr set/all-pherc-p4.zarr set/gp23.zarr 9.6; echo SET
