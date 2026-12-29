#!/bin/bash
# branch.sh K: is what a look of the long run loses on hand labels only the step size? Called by stoprule.py after part K's look, when no stop rule has bitten; the run waits.
# The figure: hand labels on papyri that are never taught (PHerc0306B, 0343, Paris 4's boxes), the save less the start (S60), the plain mean of the three AUC differences with its error (handjudge.py sum).
# Rule, written on 28 December 2026, 02:20 UTC, before the look at 75,000:
#  the plain save's mean is at or over the start: no branch, the run goes on.
#  else a branch from the same save: 4,000 crops, the rate falling by half a cosine from where it stands to a hundredth, the first 4,000 of the next part's list (the run trains the same ones after it), nothing else changed, the average of the weights over 500 crops (.998, as the arms had: over 2,000 it would still hold the weights from before the fall). Nothing of it goes back into the run. The same judges.
#   branch at or over the start:            it was the step size; the run goes on, and every later look gets a branch.
#   branch under it by two errors or more:  the net learns the readers' habits and pays for it elsewhere: the run halts here (CONTSTOP), the share is settled anew of hand labels.
#   between the two (under, by less than two errors): not decided: the run goes on for one part and gets a branch again; if that one is under the start too, by whatever, it halts.
#  What speaks against an easy pass, known before: arm C (20,000 crops, its rate had fallen) stood .018 +- .007 under its start on the pair, S42 .011 +- .005. The stop at -.03 on the pair stays as it is.
#  Since 28 December, 03:00 UTC: it halts nothing, it is reported, at the looks after 150,000 and 225,000; its reading runs beside the next part. Its first answer, at 75,000: the second case.
#  At 150,000 fall.sh takes its place: two branches, and what follows from them.
# From the second branch on the run waits only for the training; the reading runs beside the next part, and a bad answer halts it at that part's end (br/halt).
# (Its words go where stoprule.py's go: contrun.log is written at an offset, so nothing may append to it by itself.)
# Beside it, choosing nothing: the four columns, and the mean of the averaged weights of the part's end and the two saves 4,000 and 8,000 crops before (keepsaves.sh, avg.py).
K=$1; D=/root/arm/long2; cd $D; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; PART=37500 N=${N:-4000}; k=$(printf %02d $K) e=$(((K+1)*PART)); p=$(printf %02d $((K+1))); s=c2-$k b=${B:-br-$k}; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; mkdir -p br; say() { echo "$(date -u +%H:%M:%S) $*"; }
hand() { (cd /root/ph1; python3 /root/maxg/tools/ph2/p4pair.py S60 $1) > br/p4-$1.txt 2>&1; python3 ../handjudge.py sum $1 S60 ../un/$1.bin ../un/start.bin br/p4-$1.txt > br/hand-$1.txt 2>&1; tail -n 1 br/hand-$1.txt; }
mean() { sed -n 's/^HAND LABELS .* \([+-][0-9.]*\) +- \([0-9.]*\), mean.*/\1 \2/p' br/hand-$1.txt; }
touch br/always   # (28 December, 03:00 UTC: a branch halts nothing any more, it is only reported, and its reading runs beside the next part)
say "HAND $s: $(hand $s)"; read m err <<< "$(mean $s)"; [ -n "$m" ] || { say "BRANCHFAILED $s: no figure for the save"; exit 0; }
[ -e br/always ] || [ -n "$FORCE" ] || awk -v m=$m 'BEGIN{exit !(m<0)}' || { say "BRANCH $k: the save is not under the start, no branch"; exit 0; }
read T FL < plan; [ $((e+PART)) -le $T ] || { say "BRANCH $k: the run is at its end, no branch"; exit 0; }
[ -s part-$p.lst ] || { say "BRANCHFAILED $k: part $p has no list"; exit 0; }
lr=$(python3 -c "import math,sys; e,T,F=map(int,sys.argv[1:]); print('%.6g'%(3e-4*(.01+.99*.5*(1+math.cos(math.pi*max(e-F,0)/max(T-F,1))))))" $e $T $FL)
if [ ! -s br/$b.nwc ]; then mkdir -p br/$b; [ -s br/$b/last.nwc ] || cp keep/$s.nwc br/$b/last.nwc
  env -u NWC_SEARCH -u NWC_TUNE NWC_CACHE=/root/cache-b NWC_STORE_BF16=40 NWC_VRAM=14000M timeout 1500 /root/maxx/out/first24 train part-$p.lst br/$b --hold /root/ph2/run/mix.boxes --async 1 --degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p 512 --from keep/$s.nwc --heads .2 --lr $lr --hide 0 --cut 0 --curve 0 --stretch 0 --grey 0 --axis /root/arm/axis.tsv --workers 16 --steps $((e+N)) --flat $e --stop $((e+N)) --save $N --warmup 300 --ramp 9 --ema .998 --seed 43 --share -,0,1,1,-$e >> br/$b.log 2>&1
  n=$(tail -n 1 br/$b/train.tsv | cut -f1); [ "${n:-0}" -ge $((e+N-1)) ] || { say "BRANCHFAILED $k at step $n: $(grep -v '^step' br/$b.log | tail -n 2 | cut -c1-300)"; exit 0; }
  mv br/$b/last.nwc br/$b.nwc; (cd br; sha256sum $b.nwc > $b.sha256); [ -n "$DRY" ] || ln br/$b.nwc br/$b.sha256 /root/spot/keep/arms/ 2> /dev/null; say "BRANCH $k trained, $N crops from rate $lr: loss by quarters $(awk -F'\t' -v N=$N -v e=$e '$1>e{i=int(($1-e-1)/(N/4));s[i]+=$2;n[i]++}END{for(j=0;j in n;j++)printf "%.3f ",s[j]/n[j]}' br/$b/train.tsv)"; fi
[ -n "$DRY" ] && exit 0
verdict() { REF=/root/arm/un/start.bin VRAM=14000M bash ../elsewhere.sh $b $D/br/$b.nwc > br/e-$b.txt 2>&1; say "HAND $b: $(hand $b)"; grep MEAN br/e-$b.txt; read m err <<< "$(mean $b)"; [ -n "$m" ] || { say "BRANCHFAILED $k: the branch was not read"; return 0; }
  v=$(awk -v m=$m -v e=$err 'BEGIN{print (m>=0?"up":(m<=-2*e?"down":"between"))}'); echo "$m +- $err $v" > br/verdict-$k
  case $v in up) touch br/always; rm -f br/between; say "BRANCH $k: at or over the start ($m +- $err): it was the step size, the run goes on";;
  down) say "BRANCH $k: under the start by two errors ($m +- $err): reported, the run goes on"; return 0;;
  between) [ -e br/between ] && { say "BRANCH $k: under the start again ($m +- $err; before $(cat br/between)): reported, the run goes on"; return 0; }; echo "$m +- $err" > br/between; touch br/always; say "BRANCH $k: under the start by less than two errors ($m +- $err): not decided, one part more";; esac; return 0; }
rest() { local x u v; while read x u v; do env -u NWC_ACT NWC_VRAM=14000M /root/maxy/out/infer br/$b.nwc $v look/$x-$b --um $u --list p${x}look.lst --p 256 --net24 $NET --out 2.4 --holes 1 --workers 6 > look/$x-$b.log 2>&1 < /dev/null && { echo "COLUMNS $x"; nice python3 /root/r0211/turnjudge.py score p${x}look.npz .276,.760 start=look/$x-start $b=look/$x-$b; [ $x = 0211 ] && { echo "TURNS 0211"; nice python3 /root/r0211/turnjudge.py score p0211turns.npz .276,.760 start=look/$x-start $b=look/$x-$b; }; (cd ..; nice python3 ptspic.py long2/look/pt-$x-$b.npz long2/p${x}look.npz now=long2/look/$x-$b > /dev/null && mv long2/look/pt-$x-$b.npz long2/look/pts$x-$b.npz); }; done > br/col-$b.txt 2>&1 <<E
0211 9.362 /root/scans/20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr/0
1447 8.64 /root/scans/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr/0
E
  say "BRANCH $k columns: $(grep '^all' br/col-$b.txt | sed 's/.*(\([^)]*\)).*/\1/' | tr '\n' ' ')"
  local a=$(printf %06d $((e/4000*4000))) c=$(printf %06d $((e/4000*4000-4000))); [ -s avg/$a.nwc ] && [ -s avg/$c.nwc ] && { nice python3 /root/maxg/tools/ph2/avg.py br/avg-$k.nwc avg/$c.nwc avg/$a.nwc keep/$s.nwc > br/avg-$k.log 2>&1 && REF=/root/arm/un/start.bin VRAM=14000M bash ../elsewhere.sh av-$k $D/br/avg-$k.nwc > br/e-av-$k.txt 2>&1; say "HAND mean of three saves: $(hand av-$k)"; }; say "BRANCH $k all read"; }
if [ -e br/always ]; then (verdict; rest) < /dev/null 2>&1 & disown; exit 0; fi
verdict; r=$?; rest < /dev/null 2>&1 & disown; exit $r
