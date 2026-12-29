#!/bin/bash
# gp.sh (on the rented machine, in /root/gp, after gp23.py wrote c/): the scan's shards, the written faces (stripseg.py) of the 2023 letters' canvases into g/
. /root/env.sh; export PYTHONPATH=/root/lp MAX_BOX=/root/lab/out/box; V=20260411134726-2.400um-0.2m-78keV-masked.zarr; J=${J:-24}
python3 tools/ctget.py ct PHercParis4/$V 2 - < b.boxes || exit 1; echo CT
rm -rf g; for k in $(seq 0 $((J - 1))); do OMP_NUM_THREADS=2 python3 -W ignore tools/stripseg.py ct/$V/2 g $(ls -d c/* | grep -vE "20230813|20230611014200" | awk "NR%$J==$k") > seg$k.txt 2>&1 & done; wait; cat seg*.txt | grep -v all: | sort; echo FACES
