#!/bin/bash
# go3.sh (on the rented machine, in /root, beside go2.sh's stos): the rest of 0139 (pick0139b.tsv) by the four 9 um nets, reverse order, on b2/maps
sed '/^python3 render.py places out/,$d' go.sh > setup3.sh; . ./setup3.sh; set +e
[ -d b2/maps ] || (cd lab && PYTHONPATH=/root/lp python3 tools/teach/segplaces.py s0139 pick0139b.tsv ../b2); ls b2/maps | wc -l
python3 render3.py b2/maps om2 --half 8 && echo LAYERS && python3 nets3.py b2/maps om2 v3=ink_9um@reader-v3:w/v3.pth v4=ink_9um@reader-v4:w/v4.pth m6=ink_9um@rectina-m4:w/m6.pth studio=studio@softloss-20261023:w/studio.safetensors --shifts 0 --rev && echo NETS2
