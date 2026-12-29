#!/bin/bash
# t1.sh maps | train: trial 1 (docs/ink3d.md): the trial that read .725 once more, its 762 windows on scans of 8.6 to 9.4 um asked, where no label knows, what the 9.6 um net "now" says. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; M=/root/max; T=$M/tools/ph2/teach.py; SC=20250821151531,20261223220525,20261223201937,20250804142305,20250728152254,20261223152530,20250820143440,20261223155235,20261223203033,20261223201402,20261223151716; say() { echo "$(date -u +%H:%M) $*"; }
case $1 in maps) export NWC_STORE_BF16=0.1 NWC_VRAM=12000M; python3 $T at mix-2400.lst teach/at $SC; while IFS='	' read -r ct um s; do [ -s teach/out/$s.done ] && continue; [ "$(cat teach/raw/$s/windows.tsv 2>/dev/null | wc -l)" = "$(wc -l < teach/at/$s.at)" ] && continue; mkdir -p teach/raw/$s teach/out
  $M/out/infer keep/now.nwc $ct teach/none --um $um --p 256 --raw teach/raw/$s --at teach/at/$s.at --holes 1 --workers 10 2>&1 < /dev/null | tail -1 | cut -c1-150; done < teach/at/scans.tsv; say MAPSREAD ;;
join) JOBS=${JOBS:-10} nice -n 19 python3 $T map teach/at teach/raw teach/out && python3 $T list mix-2400.lst teach/out mix-t1.lst && say MAPSJOINED || say MAPSFAILED ;; esac
