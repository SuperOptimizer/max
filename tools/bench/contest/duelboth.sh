# duelboth.sh NEW OLD [UM]: two laid strips (prefixes) judged by duel.py from both sides, then in cm2 (duelsum.py). fibstep.txt beside NEW gives the likenesses
A=$1; B=$2; export UM=${3:-9.362} NP=${NP:-20}; . /root/env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; P="nice python3 -W ignore"; F=$(dirname $A)/fibstep.txt; [ -e $B-steps0.npz ] || cp $A-steps0.npz $B-steps0.npz
$P /root/pkg/duel.py $A $B > $A-duel.txt 2>&1; $P /root/pkg/duel.py $B $A > $A-duel-back.txt 2>&1
set -- $(python3 -c "
import re; t = open('$F').read(); print(re.search(r'likeness own ([\d.]+)', t)[1], re.search(r'one turn off ([\d.]+)', t)[1], re.search(r'^all: ([\d.]+)', t, re.M)[1])"); grep "^all\|both known" $A-duel.txt $A-duel-back.txt | sed 's/.*duel/duel/' | cut -c1-200; $P /root/pkg/duelsum.py $A $B $1 $2 $3 $UM | tee $A-duelsum.txt; echo "$(date -u +%T) DUELS DONE"
