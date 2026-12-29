#!/bin/bash
# cov1447.sh: crops and strokes of PHerc1447's whole strip (once before the dark patches and the held-out columns are cut, for the plan's figures; again after)
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SCANS=/root/scans VOLGET=/root/scans; N=/root/maxn/tools
for v in w1447/s/*-x*[0-9].zarr; do [ -s $v/.zattrs ] || cp /root/lab/u1447/PHerc1447-z04608-y03072-x03072.zarr/.zattrs $v/; done
cat w1447/w/*.lst | sed "s#/root/arm/w1447/lab/#/root/arm/w1447/s/#" > w1447/win.lst; COUNTS=/root/arm/w1447/counts BOXES=/root/ph2/run/mix.boxes JOBS=9 python3 $N/ens/cover.py w1447/pieces.tsv w1447/win.lst | tail -3; cut -f5 w1447/pieces.tsv > w1447/pieces.lst; wc -l w1447/pieces.lst
JOBS=8 python3 strokes3.py w1447/pieces.lst w1447/pieces.npy; echo "$(date -u +%H:%M:%S) COV1447DONE"
