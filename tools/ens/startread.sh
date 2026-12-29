#!/bin/bash
# startread.sh: beside part 0: the start of the long run (S60) on the turns of 0211 (its columns are read) and on 1447's columns; and there, for the stroke arms' account, S42 and the last run's save
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; say() { echo "$(date -u +%H:%M:%S) $*"; }; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 L=long2/look; J="python3 /root/r0211/turnjudge.py score"
S0=/root/scans/20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr/0 S1=/root/scans/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr/0
inf() { [ -s $3.ok ] && return; env -u NWC_ACT NWC_VRAM=13000M timeout 4000 /root/maxy/out/infer $1 $2 $3 --um $4 --list $5 --p 256 --net24 $NET --out 2.4 --holes 1 --workers 6 > $3.log 2>&1 < /dev/null && echo ok > $3.ok; say "read $3: $(tail -n 1 $3.log | cut -c1-110)"; }
inf stroke/keep/S60.nwc $S0 $L/0211-start 9.362 long2/start0211.lst; inf stroke/keep/S60.nwc $S1 $L/1447-start 8.64 long2/p1447look.lst
$J long2/p0211turns.npz .276,.760 last=$L/0211-big07 start=$L/0211-start > stroke/turns.txt 2>&1; say "TURNS last run, start: $(grep '^all' stroke/turns.txt)"
inf stroke/keep/S42.nwc $S1 stroke/1447-S42 8.64 long2/p1447look.lst; inf /root/ph2/long/keep/big-07.nwc $S1 stroke/1447-last 8.64 long2/p1447look.lst
$J long2/p1447look.npz .276,.760 last=stroke/1447-last S42=stroke/1447-S42 S60=$L/1447-start > stroke/v1447.txt 2>&1; say "COLUMNS 1447 last run, S42, S60: $(grep '^all' stroke/v1447.txt)"; say STARTREADDONE
