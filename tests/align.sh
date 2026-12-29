#!/bin/sh
# align.sh DIR [train options, as --net24 ..]: trains on mkblob.py's item and on its misaligned twin; the first loss must end far under the second
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
[ -n "$NWC_MCC" ] || export NWC_MCC=$HM/win/mcc/mcc.exe NWC_CACHE=$HM/max-cache NWC_TUNE=0 NWC_SEARCH=0 NWC_ACT=bf16
d=$1; shift
for t in items bad; do rm -f "$d/$t/last.nwc"; out/train "$d/$t.tsv" "$d/$t" --p 96 --steps 200 --warmup 20 --save 100 "$@" 2>&1 | grep -v '^nwc plan' | sed "s/^/$t: /"; done
