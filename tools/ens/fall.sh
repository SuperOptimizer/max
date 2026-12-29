#!/bin/bash
# fall.sh 3: after the long run's look at 150,000 crops: does the rate begin to fall now, and with which labels? Called by stoprule.py; the run waits (both branches trained one after the other, 13 minutes; read side by side with the card free, about as many).
# Rule, written on 28 December 2026, 04:40 UTC, before the look:
#  1. The fall. Columns of 0211 and 1447 (agreeauc.py, "all": the readers' ink from blank; the mean of both), this save less the one of 75,000: up by less than two errors, and the fall begins at once: 262,500 crops in all, flat to 150,000. Else the plan stays (300,000, flat to 180,000).
#  2. The labels. Two branches from this save, 4,000 crops each with the rate fallen, nothing of them goes back into the run:
#     a (br-03): the first 4,000 crops of part 04, as ever.
#     b (be-03): 4,000 of part 04 with hand labels .35 (endlist.py), and the readers' marks only where they agree: --sharp .05,.59 on the stretched scale (mean .30 and .56; ink and blank made hard, between them not known; hand labels are hard already).
#     b is taken if its columns are at most .005 under the save's own and its hand labels (0306B, 0343, Paris 4: the mean of the three) are not under the save's own by more than their paired error.
#     A tie: its columns within .01 of a's, and its hand labels not under a's: then b too, if Paris 4's boxes still lie under the START by over two errors at this save.
#     Else a: the marks as they are.
#  The columns are judged by the readers' mean on all ground, so the ground where they differ speaks for a; on agreed ground alone the same figures stand beside, for the report.
#  b taken: EXTRA (--sharp .05,.59) for the run from part 04 on (first24-extra.sh), KINDS and SHARE with hand labels .35 from part 05 on (KINDS-end, SHARE-end; part 04 is drawn already, .20).
#  0211's two held-out turns judge nothing (28 December, 05:28 UTC: they lie between taught ground, and a net that learnt that corner by heart gains .12 there and nothing on columns 4 and 8): the branches do not read them (p0211cols.lst).
# Beside it, choosing nothing: a and b on the drawn place on 1447, the mean of three saves.
K=$1; D=/root/arm/long2; cd $D; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; PART=37500 N=${N:-4000}; k=$(printf %02d $K) e=$(((K+1)*PART)); p=$(printf %02d $((K+1))); s=c2-$k; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; mkdir -p br; say() { echo "$(date -u +%H:%M:%S) $*"; }
S0=/root/scans/20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr/0 S1=/root/scans/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr/0
hand() { local o=br/hand-$1-$2.txt; (cd /root/ph1; python3 /root/maxg/tools/ph2/p4pair.py $2 $1) > br/p4-$1-$2.txt 2>&1; python3 ../handjudge.py sum $1 $2 ../un/$3.bin ../un/$4.bin br/p4-$1-$2.txt > $o 2>&1; sed -n 's/^HAND LABELS .* \([+-][0-9.]*\) +- \([0-9.]*\), mean.*/\1 \2/p' $o; }   # NAME REF, their files in un/
p4() { sed -n 's/^score .* \([+-][0-9.]*\) +- \([0-9.]*\)$/\1 \2/p' br/p4-$1-$2.txt; }
cols() { for x in 0211 1447; do nice python3 ../agreeauc.py look/pts$x-$1.npz n=look/pts$x-$2.npz; done > br/auc-$2-$1.txt 2>&1; sed -n 's/^all .*(\([+-][0-9.]*\)+-\([0-9.]*\))$/\1 \2/p' br/auc-$2-$1.txt | awk '{m+=$1;v+=$2*$2;n++}END{if(n==2)printf "%+.4f %.4f\n",m/2,sqrt(v)/2}'; }   # REF NAME: the mean of both scrolls' differences
for x in 0211 1447; do for i in $(seq 90); do [ -s look/pts$x-$s.npz ] && break; sleep 4; done; done   # (lookpics.sh makes them just after the look)
read c ce <<< "$(cols ${WAS:-c2-01} $s)"; read h he <<< "$(hand $s S60 $s start)"; read q qe <<< "$(p4 $s S60)"; say "FALL $s: columns less those at 75,000 ${c:-?} +- ${ce:-?}; hand labels less the start ${h:-?} +- ${he:-?}, Paris 4 ${q:-?} +- ${qe:-?}"
F=keep; [ -n "$c" ] && awk -v c=$c -v e=$ce 'BEGIN{exit !(c<2*e)}' && F=now
[ -n "$DRY" ] && { say "dry: fall $F"; exit 0; }
[ -s part-$p.lst ] || { [ $F = now ] && echo "262500 150000" > plan; say "FALLFAILED part $p has no list; fall $F, labels as they are"; exit 0; }
trainb() { local b=$1 L=$2 n; shift 2; [ -s br/$b.nwc ] && return 0; mkdir -p br/$b; [ -s br/$b/last.nwc ] || cp keep/$s.nwc br/$b/last.nwc
  env -u NWC_SEARCH -u NWC_TUNE NWC_CACHE=/root/cache-b NWC_STORE_BF16=40 NWC_VRAM=14000M timeout 1500 /root/maxx/out/first24 train $L br/$b --hold /root/ph2/run/mix.boxes --async 1 --degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p 512 --from keep/$s.nwc --heads .2 --lr 3e-4 --hide 0 --cut 0 --curve 0 --stretch 0 --grey 0 --axis /root/arm/axis.tsv --workers 16 --steps $((e+N)) --flat $e --stop $((e+N)) --save $N --warmup 300 --ramp 9 --ema .998 --seed 43 --share -,0,1,1,-$e "$@" >> br/$b.log 2>&1
  n=$(tail -n 1 br/$b/train.tsv | cut -f1); [ "${n:-0}" -ge $((e+N-1)) ] || { say "FALLFAILED $b at step $n: $(grep -v '^step' br/$b.log | tail -n 2 | cut -c1-300)"; return 1; }
  mv br/$b/last.nwc br/$b.nwc; (cd br; sha256sum $b.nwc > $b.sha256); ln br/$b.nwc br/$b.sha256 /root/spot/keep/arms/ 2> /dev/null; say "BRANCH $b trained: loss by quarters $(awk -F'\t' -v N=$N -v e=$e '$1>e{i=int(($1-e-1)/(N/4));s[i]+=$2;n[i]++}END{for(j=0;j in n;j++)printf "%.3f ",s[j]/n[j]}' br/$b/train.tsv)"; }
readb() { local b=$1 l=$2 x u v; REF=/root/arm/un/start.bin VRAM=14000M flock $l bash ../elsewhere.sh $b $D/br/$b.nwc > br/e-$b.txt 2>&1
  for x in 0211 1447; do [ $x = 0211 ] && u=9.362 v=$S0 || u=8.64 v=$S1; flock $l env -u NWC_ACT NWC_VRAM=14000M /root/maxy/out/infer br/$b.nwc $v look/$x-$b --um $u --list $([ -s p${x}cols.lst ] && echo p${x}cols.lst || echo p${x}look.lst) --p 256 --net24 $NET --out 2.4 --holes 1 --workers 8 > look/$x-$b.log 2>&1 < /dev/null
    (cd ..; nice python3 ptspic.py long2/look/pt-$x-$b.npz long2/p${x}look.npz now=long2/look/$x-$b > /dev/null && mv long2/look/pt-$x-$b.npz long2/look/pts$x-$b.npz); done
  for x in 0211 1447; do echo "COLUMNS $x"; nice python3 /root/r0211/turnjudge.py score p${x}look.npz .276,.760 start=look/$x-start $b=look/$x-$b; done > br/col-$b.txt 2>&1 & disown; }
A=br-$k B=be-$k; nice python3 ../endlist.py part-$p.lst all.tsv br/end-$p.lst - $N > br/end-$p.log 2>&1; say "$(tail -n 1 br/end-$p.log)"
trainb $A part-$p.lst && trainb $B br/end-$p.lst --sharp .05,.59 || { [ $F = now ] && echo "262500 150000" > plan; say "FALL $F; no pair of branches, labels as they are: plan $(cat plan)"; exit 0; }
readb $A /root/arm/card.lock & a1=$!; readb $B /root/arm/card2.lock & a2=$!; wait $a1 $a2
read ca cae <<< "$(cols $s $A)"; read cb cbe <<< "$(cols $s $B)"; read ha hae <<< "$(hand $A $s $A $s)"; read hb hbe <<< "$(hand $B $s $B $s)"; read hab habe <<< "$(hand $B $A $B $A)"
say "BRANCHES less the save: a columns ${ca:-?} +- ${cae:-?}, hands ${ha:-?} +- ${hae:-?}; b columns ${cb:-?} +- ${cbe:-?}, hands ${hb:-?} +- ${hbe:-?}; b less a, hands ${hab:-?} +- ${habe:-?}"
W=$(awk -v ca=${ca:-x} -v cb=${cb:-x} -v hb=${hb:-x} -v he=${hbe:-0} -v hab=${hab:-x} -v q=${q:-0} -v qe=${qe:-1} 'BEGIN{if(ca=="x"||cb=="x"||hb=="x"||hab=="x"){print "a, unread";exit} if(cb>=-.005&&hb>=-he){print "b";exit} if(cb>=ca-.01&&hab>=0&&q<-2*qe){print "b, tie";exit} print "a"}')
[ $F = now ] && echo "262500 150000" > plan; case $W in b*) echo "--sharp .05,.59" > EXTRA; for x in KINDS SHARE; do [ -s $x-end ] && cp $x $x-3 && cp $x-end $x; done;; esac
say "FALL $F, labels $W: plan $(cat plan), extra '$(cat EXTRA 2> /dev/null)'"
( bash ../annlook.sh br$k=$D/br/$A.nwc be$k=$D/br/$B.nwc >> ../ann/ann.log 2>&1
  a=$(printf %06d $((e/4000*4000))) c=$(printf %06d $((e/4000*4000-4000))); [ -s avg/$a.nwc ] && [ -s avg/$c.nwc ] && nice python3 /root/maxg/tools/ph2/avg.py br/av-$k.nwc avg/$c.nwc avg/$a.nwc keep/$s.nwc > br/avg-$k.log 2>&1 && readb av-$k /root/arm/card.lock ) < /dev/null > /dev/null 2>&1 & disown; exit 0
