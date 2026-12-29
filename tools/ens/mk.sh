#!/bin/bash
# mk.sh K [CROPS 37500]: the list of the long run's part K, out of all.tsv as it is now (a new strip is put into all.tsv and SHARE between two parts, so it joins without a new start). SHARE: file with papyrus=share,.. ; pieces that the last run and the parts before saw come after those nobody saw. Checked before it counts: held-out boxes, levels, nets, every chunk at hand
cd /root/arm/long2; . /root/env.sh; export PYTHONPATH=/root/maxn/tools/ens:/root/maxn/tools/ph2:/root/maxn/tools PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 SCANS=/root/scans VOLGET=/root/scans; N=/root/maxn/tools; K=$(printf %02d $1); C=${2:-37500}
P=$(ls /root/ph2/long/big-[0-9][0-9].lst $(ls part-[0-9][0-9].lst 2>/dev/null | awk -v k=part-$K.lst '$0<k') | tr '\n' ',')
if [ ! -s n-$K.lst ]; then   # (a list that is drawn already and only lacked chunks stays as it is: what was fetched for it would change what is at hand, and with it the draw)
A=all.tsv; [ $1 -gt 0 ] && [ -n "${ATHAND=20260427095331 20260323091048 20260411134726}" ] && { A=all-$K.tsv; PASS=fresh-$K.lst python3 athand.py all.tsv $A $ATHAND || exit 1; }   # (three whole scrolls at 2.4 um: from the second part on only what lies on the disk)
awk -F'\t' '!f{c[$0]++;next}!(($1=="hand"||$1=="p4")&&c[$5]>='${CAP:-6}')' ${P//,/ } f=1 $A > cap-$K.tsv && A=cap-$K.tsv   # (a hand-labelled piece that has been seen CAP times gives its place to others)
[ $1 -gt 1 ] && [ ! -s n-$K.lst ] && DO=1 nice python3 evict.py all.tsv part-$(printf %02d $(($1-1))).lst ${P%,} ${EVICT-20250521135224 20250821151531 20250521115057 20250728152254 20250804142305 20250821151648 20251124083638}   # (scans of 2 MB a chunk: what has been seen and no crop of the part that trains needs makes room for unseen ground)
[ -s KINDS ] && export KINDS=$(cat KINDS)   # (the kinds inside a papyrus, if they are to differ from longlist.py)
VISITS=1667c:mean=.9,hand=.5,p4=.5,map=.15,mean=.5,rows=.5 ROWL=rows.lst SHARE=$(cat SHARE) PAST=${P%,} PART=$C python3 longlist.py n-$K.lst $A $C $((60+$1)) > mk-$K.log 2>&1 || { tail -3 mk-$K.log; exit 1; }
fi
python3 /root/arm/zbar.py /root/arm/judge-thirds.tsv n-$K.lst >> mk-$K.log 2>&1 # (the thirds kept as judges)
python3 $N/ph2/near.py n-$K.lst /root/ph2/run/mix.boxes >> mk-$K.log 2>&1 && python3 $N/labelnets.py n-$K.lst >> mk-$K.log 2>&1 && python3 $N/ph2/havit.py n-$K.lst > have-$K.log 2>&1 || { echo "NOT READY $K: $(tail -n 1 mk-$K.log | cut -c1-200) / $(tail -n 1 have-$K.log | cut -c1-200)"; exit 1; }
n=$(wc -l < n-$K.lst); [ $n -lt $C ] && head -n $((C-n)) n-$K.lst > pad-$K && cat pad-$K >> n-$K.lst && rm pad-$K   # (the draw's shares are rounded: a handful short)
mv n-$K.lst part-$K.lst; rm -f all-$K.tsv cap-$K.tsv; echo "PART $K: $(wc -l < part-$K.lst) crops; $(tail -n 1 have-$K.log)"
