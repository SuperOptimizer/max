#!/bin/bash
# cut1447.sh: PHerc1447's dark patches and held-out columns 11 and 39 out of the stretched volumes, the check, then the crops and strokes anew
cd /root/arm; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 JOBS=8; python3 cutpts.py w1447/pts.npz w1447/s; DRY=1 python3 cutpts.py w1447/pts.npz w1447/s; rm -r w1447/counts; mkdir w1447/counts; bash cov1447.sh; echo "$(date -u +%H:%M:%S) CUT1447DONE"
