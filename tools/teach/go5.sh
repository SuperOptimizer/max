#!/bin/bash
# go5.sh (on the rented machine, in /root/lab, after go3.sh): the rest of 0139 from maps to canvases: votes without stos, dense.py, specks.py (.67 mm2, 2 mm), the written face (stripseg.py), all as in step 1
. /root/env.sh; export PYTHONPATH=/root/lp; V=20250728140407-9.362um-1.2m-113keV-masked.zarr; J=${J:-16}
[ -x out/box ] || MCCDIR=/root/mcc NWC=/root/nwc sh build.sh box splat || exit 1
ls s0139/*/canon.tif > /dev/null 2>&1 || python3 tools/teach/seg0139.py s0139 --full
[ -s b2.boxes ] || python3 - > b2.boxes <<'P'
import glob, numpy as np
S = set()
for f in glob.glob("../b2/maps/*.npz"):
    p = np.load(f)["P"]; p = p[np.isfinite(p).all(-1)]
    for k in range(3):
        for s in (-30, 30): q = p.copy(); q[:, k] += s; S |= set(np.unique((np.maximum(q, 0) // 1024).astype(int) @ (10000, 100, 1)).tolist())
for v in sorted(S): z, y, x = v // 10000 * 1024, v // 100 % 100 * 1024, v % 100 * 1024; print("%d,%d,%d,%d,%d,%d" % (z, y, x, z + 1, y + 1, x + 1))
P
python3 tools/ctget.py ct PHerc0139/$V 0 - < b2.boxes; [ "$1" = prep ] && exit
[ -e m2/om ] || { mkdir -p m2; ln -s /root/om2 m2/om; }
rm -rf z2 z2s; for k in $(seq 0 $((J - 1))); do python3 -W ignore tools/teach/votes0139.py ../b2 m2 s0139 z2 --nostos --part $k/$J > votes$k.txt 2>&1 & done; wait; grep -l Error votes*.txt && exit 1
python3 tools/teach/dense.py z2/all z2/kept > dense.txt; python3 tools/teach/specks.py z2/all z2/kept z2/cut .67 2 > specks.txt; tail -n 1 dense.txt specks.txt
for k in $(seq 0 $((J - 1))); do python3 -W ignore tools/stripseg.py ct/$V/0 z2s $(ls -d z2/cut/* | awk "NR%$J==$k") > seg$k.txt 2>&1 & done; wait; grep -h all: seg*.txt; for d in z2s/*; do cp z2/cut/$(basename $d)/code.png $d/; done; echo CANVASES
