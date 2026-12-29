#!/bin/bash
# draw6.sh FROM TO: the bridge's lists (run6.sh), drawn ahead out of the small pool p6/all6.tsv (mkpool6.py) into long2/pre, as mk.sh would: least shown first, half a visit a part at most for each piece, the shares of p6/SHARE; the lists before are p6/past (paths of PHerc1667's volumes as they are now). CAP: hand-labelled pieces shown so often go out
cd /root/arm/long2; . /root/env.sh; export PYTHONPATH=/root/maxn/tools/ens:/root/maxn/tools/ph2:/root/maxn/tools PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 SCANS=/root/scans VOLGET=/root/scans; N=/root/maxn/tools; C=37500; mkdir -p pre; export KINDS=$(cat KINDS); Q=/root/arm/p6
for k in $(seq $1 $2); do K=$(printf %02d $k); [ -s pre/part-$K.lst ] && continue; P=$(ls $Q/past/*.lst $(ls pre/part-[0-9][0-9].lst 2>/dev/null) | tr '\n' ',')
  awk -F'\t' '!f{c[$0]++;next}!(($1=="hand"||$1=="p4")&&c[$5]>='${CAP:-9}')' ${P//,/ } f=1 $Q/all6.tsv > pre/cap.tsv
  VISITS=hand=.5,p4=.5,map=.15,mean=${MEANV:-.5},rows=.5 ROWL=$Q/rows.lst SHARE=$(cat $Q/SHARE) PAST=${P%,} PART=$C nice python3 longlist.py pre/n-$K.lst pre/cap.tsv $C $((60+k)) > pre/mk-$K.log 2>&1 || { echo "DRAW6FAILED $K $(tail -n 2 pre/mk-$K.log | cut -c1-300)"; exit 1; }
  python3 /root/arm/zbar.py /root/arm/judge-thirds.tsv pre/n-$K.lst >> pre/mk-$K.log 2>&1; nice python3 $N/ph2/near.py pre/n-$K.lst /root/ph2/run/mix.boxes >> pre/mk-$K.log 2>&1 && nice python3 $N/labelnets.py pre/n-$K.lst >> pre/mk-$K.log 2>&1 || { echo "DRAW6FAILED $K checks $(tail -n 1 pre/mk-$K.log | cut -c1-300)"; exit 1; }
  n=$(wc -l < pre/n-$K.lst); [ $n -lt $C ] && head -n $((C-n)) pre/n-$K.lst > pre/pad && cat pre/pad >> pre/n-$K.lst; mv pre/n-$K.lst pre/part-$K.lst; s=$(python3 -c "
import sys; s=set()
for f in sys.argv[2].split(','): s|=set(open(f).read().split('\n'))
L=open(sys.argv[1]).read().rstrip('\n').split('\n'); print('%.3f'%(sum(l not in s for l in L)/len(L)))" pre/part-$K.lst ${P%,}); printf '%s\t%s\n' $K $s >> pre/fresh.tsv; echo "$(date -u +%T) DRAW6 $K: $(wc -l < pre/part-$K.lst) crops ($n drawn), never shown $s"; done; echo DRAW6DONE
