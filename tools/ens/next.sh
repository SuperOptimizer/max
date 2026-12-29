#!/bin/bash
# next.sh: the ensemble experiment's order: the control, the ensemble's arm, the 9.6 um net's quick answer, the hand labels' arm. In /root/ph2/run
cd /root/ph2/run; until grep -qE "ARM C DONE|ARMFAILED|NOROOM" arm-C.log; do sleep 1; done
until [ -s pr-E.lst.ok ]; do sleep 1; done; bash arm.sh E pr-E.lst > arm-E.log 2>&1; bash extra.sh pr-C pr-E s-9000 > extra-E.log 2>&1
bash quick96.sh ens96 pr-E.lst.items > quick96.log 2>&1
bash arm.sh H pr-H.lst > arm-H.log 2>&1; bash extra.sh pr-C pr-H > extra-H.log 2>&1; echo NEXTDONE
