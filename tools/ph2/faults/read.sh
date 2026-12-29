#!/bin/bash
# read.sh NET(n24|n96): every scan of scans.tsv at its windows, one net, on the laptop's card (behind win/gpu.sh); WK: the working folder; ONLY: scans whose name holds this; FINE: the windows whose fine pieces are here; NOW: the 9.6 um net's file
H=$(cygpath -m ~); cd "${WK:-.}"; export NWC_MCC=$H/win/mcc/mcc.exe NWC_CACHE=${NWC_CACHE:-$H/reader5/cache} NWC_TUNE=0 NWC_SEARCH=0 NWC_ACT=bf16 PATH=$PATH:$HOME/win/mcc/bin
I=$H/ink; n=$1; case $n in n24) C=$I/runs/ph2/m-9000.nwc; O="--net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4"; export NWC_STORE_BF16=40 NWC_VRAM=11000M;; n96) C=$NOW; O=;; esac
while IFS=$'\t' read -r s um; do [[ $s == *${ONLY:-}* ]] || continue; [ -e raw/$n/$s/done ] && continue; [ -e at/$s.at ] || continue; mkdir -p raw/$n/$s; A=at/$s.at; F=; lv=0; u=$um; case $um in 2.*) lv=2; u=$(awk "BEGIN{print $um*4}"); [ $n = n24 ] && F="--fine ct/$s/0" && u=9.6 && mkdir -p at24 && paste <(awk -F'\t' -v s="$s" 'index($3,s) {print $2 "." $1}' windows.tsv) at/$s.at | awk -v p="${FINE:-.}" '$1 ~ p {printf "%d %d %d\n", $2+.5, $3+.5, $4+.5}' > at24/$s.at && A=at24/$s.at;;   # (--fine: whole voxels of level 2)
    esac
  $I/max/out/infer.exe $C ct/$s/$lv none --um $u --p 256 --raw raw/$n/$s --at $A --holes 1 --workers ${WO:-4} $O $F < /dev/null 2>&1 | tail -3 && [ $(ls raw/$n/$s | grep -c u8) -ge $(wc -l < $A) ] && touch raw/$n/$s/done; echo "$n $s $(ls raw/$n/$s | grep -c u8) of $(wc -l < $A)"
done < scans.tsv
