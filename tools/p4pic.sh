#!/bin/bash
# p4pic.sh STEP: the two Paris 4 label places and the p4h boxes with arm C, step 10,000 and STEP (p4hs.sh STEP first)
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
cd $HOME/ink; . ./env.sh; P=$HOME/wsm/venv/Scripts/python.exe; s=$1
while read b <&3; do gpu timeout 580 max/out/infer.exe runs/ink-l1/step$s.nwc tr/p4ct.zarr tr/p4b/k$s.zarr --um 9.6 --box $b 2>&1 | tail -1; done 3< tr/p4b/b.txt
o=$HM/ink/pics/step$s; mkdir -p $o; $P max/tools/valview.py tr/p4ct.zarr $HM/labels/set/all-pherc-p4.zarr tr/p4b 9.6 "arm C=tr/p4b/C.zarr" "step 10000=tr/p4b/k10.zarr" "step $s=tr/p4b/k$s.zarr"; for k in 0 1; do cp tr/p4b/place$k.png $o/paris4-place$k.png; done
for b in 0 1 2 3; do $P max/tools/valview.py tr/p4h/b$b/p4h-b$b/vol9.zarr tr/p9/b$b/lab.zarr tr/p9/b$b 9.362 "arm C=tr/p9/b$b/C.zarr" "step 10000=tr/p9/b$b/k10.zarr" "step $s=tr/p9/b$b/k$s.zarr"; for k in 0 1; do cp tr/p9/b$b/place$k.png $o/p4h-b$b-$k.png; done; done
for k in 0 1 2; do cp v1451/place$k.png $o/1451-place$k.png; done; ls $o
