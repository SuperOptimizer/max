#!/bin/bash
# j1667.sh: PHerc1667's canonical labels (the finished boxes) into the long run: waits for the files, joins, cuts, names the set 1667c. "add" is a word of its own
cd /root/arm; export LV="0.60 1.00" DOWN=4 KNOWN=1; S=20251217075048-2.399um-0.2m-78keV-masked.zarr; n=${1:-14}
bash join.sh prep 1667 $S 2.399 999999 $n || exit 1
bash join.sh cut 1667 $S 2.399 999999 $n
[ -s jump/j1667.npz ] && echo jumps there
date -u +%T
