#!/bin/sh
# time.sh: the ink net's step times and memory at 256^3 on this machine's GPU (untuned)
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
export NWC_MCC=$HM/win/mcc/mcc.exe NWC_CACHE=$HM/max-cache NWC_TUNE=0 NWC_SEARCH=0 PATH=$PATH:$HOME/win/mcc/bin
B=$HOME/max-nwc/out/examples/nets/max_ink.exe
r() { echo "-- $*"; env NET_MEM=1 "$@" 2>&1 | tail -n 8 | cut -c1-330; }
r NWC_ACT=fp8 timeout 240 $B train 5 256
r NWC_ACT=fp8 MAX_STEM=1 MAX_TAIL=1 timeout 200 $B train 5 256
r NWC_ACT=fp8 timeout 100 $B infer 5 256
r NWC_ACT=fp8 MAX_STEM=1 MAX_TAIL=1 timeout 100 $B infer 5 256
r timeout 100 $B infer 5 256
