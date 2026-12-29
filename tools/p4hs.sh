#!/bin/bash
# p4hs.sh STEP: a kept step's ink on the four p4h boxes' own volumes (tr/p9), scored beside arm C and step 10,000
cd $HOME/ink; . ./env.sh; for b in 0 1 2 3; do gpu timeout 580 max/out/infer.exe runs/ink-l1/step$1.nwc tr/p4h/b$b/p4h-b$b/vol9.zarr tr/p9/b$b/k$1.zarr --um 9.362 --box 0,0,0,328,328,328 2>&1 | grep -c "8 run"; done
cd max; $HOME/wsm/venv/Scripts/python.exe tools/p4h.py score ../tr/p4h data/p4h-boxes.tsv "armC=../tr/p9/b{b}/C.zarr" "10000=../tr/p9/b{b}/k10.zarr" "$1=../tr/p9/b{b}/k$1.zarr"
