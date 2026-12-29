#!/bin/bash
# gp3.sh (in /root/gp): the winners' other segments, canvases in c2/: the scan's shards, faces, voxels, held-out boxes out, what is known out, then the check against the two 3D maps
. /root/env.sh; export PYTHONPATH=/root/lp MAX_BOX=/root/lab/out/box; V=20260411134726-2.400um-0.2m-78keV-masked.zarr; J=20; K=new/all-pherc-p4-gp23.zarr
until ! pgrep -f "tools/gp23.py" > /dev/null; do sleep 5; done; D=$(ls -d c2/*); echo "canvases $(ls c2 | wc -l)"
python3 tools/teach/shardboxes.py b2.txt 1024 26 box $D; python3 tools/ctget.py ct PHercParis4/$V 2 - < b2.txt || exit 1; echo CT
rm -rf g2; for k in $(seq 0 $((J - 1))); do OMP_NUM_THREADS=1 python3 -W ignore tools/stripseg.py ct/$V/2 g2 $(ls -d c2/* | awk "NR%$J==$k") > sg$k.txt 2>&1 & done; wait; cat sg*.txt | grep -v all: | sort > faces2.txt; echo FACES
python3 -W ignore tools/labels3d.py set/gp24-full.zarr 18946,8174,8174 $(ls -d $PWD/g2/* | sort -r) --jobs $J > splat2.txt 2>&1; tail -1 splat2.txt
python3 tools/boxcut.py set/gp24-full.zarr data/holdout-p4.tsv 2.5 9.6; python3 tools/minus.py set/gp24-full.zarr $K set/gp24.zarr 9.6; echo SET
python3 tools/teach/shardboxes.py b512b.txt 512 20 key $D; Q=""; for k in $(cat b512b.txt); do IFS=/ read z y x <<< $k; b=$((z*512)),$((y*512)),$((x*512)),$((z*512+1)),$((y*512+1)),$((x*512+1)); Q="$Q sAq:1:$b v3q:2:$b"; done; python3 tools/fetch.py maps --threads 32 $Q | tail -1
export J=20 OMP_NUM_THREADS=1; for m in sAq/1:sA v3q/2:v3; do python3 -W ignore tools/teach/gpcheck.py g2 set/gp24.zarr maps/${m%:*} ${m#*:} ck2-${m#*:}.tsv b512b.txt; done; echo DONE
