#!/bin/bash
# predraw.sh FROM TO [CROPS]: draws the lists of the parts FROM..TO of the long run ahead, into long2/pre/, as mk.sh would one after the other (same shares, caps, judges' bars), but on this machine, where all scans lie: a fresh machine then only fetches the chunks. Fetches and evicts nothing. A list drawn ahead is thrown away when new labels come (mk.sh draws it afresh)
cd /root/arm/long2; . /root/env.sh; export PYTHONPATH=/root/maxn/tools/ens:/root/maxn/tools/ph2:/root/maxn/tools PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 SCANS=/root/scans VOLGET=/root/scans; N=/root/maxn/tools; C=${3:-37500}; mkdir -p pre; export KINDS=$(cat KINDS)
until [ -s part-07.lst ]; do sleep 5; done
cp all.tsv pre/all.tsv   # (athand.py is left out: the next machine has room for new ground of the three whole scrolls at 2.4 um)
for k in $(seq $1 $2); do K=$(printf %02d $k); [ -s pre/part-$K.lst ] && continue
  P=$(ls /root/ph2/long/big-[0-9][0-9].lst part-0[0-7].lst $(ls pre/part-[0-9][0-9].lst 2>/dev/null) | tr '\n' ',')
  awk -F'\t' '!f{c[$0]++;next}!(($1=="hand"||$1=="p4")&&c[$5]>='${CAP:-6}')' ${P//,/ } f=1 pre/all.tsv > pre/cap.tsv
  VISITS=1667c:mean=.9,hand=.5,p4=.5,map=.15,mean=.5,rows=.5 ROWL=rows.lst SHARE=$(cat SHARE) PAST=${P%,} PART=$C nice python3 longlist.py pre/n-$K.lst pre/cap.tsv $C $((60+k)) > pre/mk-$K.log 2>&1 || { echo "PREDRAWFAILED $K $(tail -n 2 pre/mk-$K.log | cut -c1-300)"; exit 1; }
  python3 /root/arm/zbar.py /root/arm/judge-thirds.tsv pre/n-$K.lst >> pre/mk-$K.log 2>&1; nice python3 $N/ph2/near.py pre/n-$K.lst /root/ph2/run/mix.boxes >> pre/mk-$K.log 2>&1 && nice python3 $N/labelnets.py pre/n-$K.lst >> pre/mk-$K.log 2>&1 || { echo "PREDRAWFAILED $K checks $(tail -n 1 pre/mk-$K.log | cut -c1-300)"; exit 1; }
  n=$(wc -l < pre/n-$K.lst); [ $n -lt $C ] && head -n $((C-n)) pre/n-$K.lst > pre/pad && cat pre/pad >> pre/n-$K.lst; mv pre/n-$K.lst pre/part-$K.lst; echo "$(date -u +%T) PRE $K: $(wc -l < pre/part-$K.lst) crops"; done
nice python3 ../partsize.py $(for k in $(seq $1 $2); do printf 'pre/part-%02d.lst ' $k; done); echo PREDRAWDONE
