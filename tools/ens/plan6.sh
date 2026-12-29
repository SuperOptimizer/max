#!/bin/bash
# plan6.sh: how far the bridge trains (long2/plan, at a constant rate): to the last part before the first one with under MINFRESH (.10) of its crops on places no crop had shown (pre/fresh.tsv, draw6.sh; 28 December: no part with under a tenth of new places)
cd /root/arm/long2; awk -F'\t' -v m=${MINFRESH:-.10} '{f[$1+0]=$2}END{k=8;while(k in f&&f[k]>=m)k++;print k*37500,k*37500}' pre/fresh.tsv > plan.t && mv plan.t plan; echo "plan $(cat plan)"
