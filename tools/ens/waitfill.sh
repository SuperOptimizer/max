#!/bin/bash
# waitfill.sh LIST OUT ROOT MINUTES: LIST with its label volumes from /root/lab/fill as soon as all that it names are filled; exit 1 after MINUTES
S=$(awk '{print $8}' $1 | sort -u | xargs -n1 basename | sed 's/.zarr$//'); e=$(($(date +%s) + $4 * 60))
while :; do m=0; for x in $S; do [ -s $3/$x.txt ] || m=$((m+1)); done; [ $m = 0 ] && break; [ $(date +%s) -gt $e ] && { echo "WAITFILL: $m of $(echo $S | wc -w) missing"; exit 1; }; sleep 3; done
sed "s#/root/lab/set/ens-#$3/ens-#" $1 > $2.t && [ $(grep -c "$3/ens-" $2.t) = $(wc -l < $1) ] && mv $2.t $2 && echo "WAITFILL $(wc -l < $2) windows"
