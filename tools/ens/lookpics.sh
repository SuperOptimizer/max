#!/bin/bash
# lookpics.sh KK ..: after each full look of the long run (contrun.sh): the held-out stretches of both scrolls as pictures (ptspic.py: readers, start, this save), so that the look's own maps may go. Deletes nothing
cd /root/arm; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for k in $*; do n=c2-$k; until [ -s long2/look/$n.txt ]; do grep -q "CONTDONE\|CONTSTOP" long2/contrun.log && [ ! -s long2/look/$n.txt ] && { sleep 60; [ -s long2/look/$n.txt ] || { echo "$(date -u +%T) LOOKPICS no look $n"; exit; }; }; sleep 5; done
  for s in 0211 1447; do nice python3 ptspic.py long2/look/pts-t.npz long2/p${s}look.npz now=long2/look/$s-$n > /dev/null && mv long2/look/pts-t.npz long2/look/pts$s-$n.npz; done
  until [ -s long2/look/col-$n.npz ] && [ -s long2/look/pic-$n.npz ] || ! pgrep -f "colpic.py|armpic.py" > /dev/null; do sleep 3; done; echo "$(date -u +%T) LOOKPICS $n: $(ls long2/look | grep "$n.npz" | tr '\n' ' ') maps $(du -smc long2/look/0211-$n long2/look/1447-$n | tail -1 | cut -f1) MB"; done
