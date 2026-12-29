# does the vote at the walls find steps put in by hand? slabs 0-2 laid once more with 36 blocks of patches a turn off
cd /root; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FIB=J EV=3e-6; M=max/tools/bench/p3; P="nice python3 -W ignore"; B=ctl; o=$B/s; mkdir -p $B; date -u
$P $M/ctln.py && NT=24 $P $M/laysheet.py J home $B/w.n $o 0 1 2 && $P $M/leaves.py $o.npz J ${o}l.npz && rm $o.npz && NP=16 $P $M/surfmap.py map ${o}l.npz J $o 4 && $P $M/bridge.py $o ${o}l.npz 16 && $P $M/levels.py $o ${o}l.npz J umb0.txt 10 14 | tail -2
$P $M/surfmap.py scan $o raw3 3 16 && $P $M/gritmask.py $o home 0 1 2 && $P $M/fibreslant.py $o 16 | tail -1 && $P $M/fibpat.py $o raw3 16 && NP=16 GAPS=lay/t-gap.npz $P $M/wallvote.py $o ${o}l.npz $B/w.n 0 2 J J3/c.n 0 2; date -u; echo CTL DONE
