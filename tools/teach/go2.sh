#!/bin/bash
# go2.sh (on the rented machine, in /root): B on 0139: toolchain, nwc, weights (go.sh's), the 9 um nets on b/maps, stos on b/stos beside them. Each step skips what is done.
sed '/^python3 render.py places out/,$d' go.sh > setup.sh; . ./setup.sh; set +e
[ -d b/stos ] || { pip install -q --break-system-packages --target /root/lp numpy scipy pyarrow tifffile imagecodecs > pip2.log 2>&1; (cd lab && PYTHONPATH=/root/lp python3 tools/teach/seg0139.py s0139 && PYTHONPATH=/root/lp python3 tools/teach/segplaces.py s0139 pick0139.tsv ../b); }; ls b/maps b/stos | wc -l
python3 stosrun.py b/stos os w/stos --near 6 --free > stos.log 2>&1 &
python3 render.py b/maps om && echo LAYERS && python3 nets.py b/maps om v3=ink_9um@reader-v3:w/v3.pth v4=ink_9um@reader-v4:w/v4.pth m6=ink_9um@rectina-m4:w/m6.pth studio=studio@softloss-20261023:w/studio.safetensors --shifts 0 && echo NETS
wait; echo ALLDONE
