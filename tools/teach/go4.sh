#!/bin/bash
# go4.sh SCROLL SET VOLUME LEVEL UM SHEET...|all (on the rented machine, in /root/sh): our own sheets: meshes, the CT shards they touch, layers (sheetrender.py), the four 9 um nets in both orders and both handednesses (sheetnets.py)
cd /root/sh; . /root/env.sh; export PYTHONPATH=/root/lp; S=$1 T=$2 V=$3 L=$4 U=$5; shift 5
[ -x out/box ] || MCCDIR=/root/mcc NWC=/root/nwc sh build.sh box || exit 1
mkdir -p dl; [ -e dl/w ] || ln -s /root/w dl/w; python3 tools/teach/sheetsget.py $S $T sheets/$S
[ "$1" = all ] && set -- $(tail -n +2 sheets/$S/sheets.tsv | cut -f1)
python3 tools/teach/sheetshards.py sheets/$S $S.boxes; python3 tools/ctget.py ct $S/$V $L - < $S.boxes || exit 1
python3 -W ignore tools/teach/sheetrender.py sheets/$S ct/$V/$L $U lay/$S "$@" --jobs 24 && echo "LAYERS $S" && until python3 -W ignore tools/teach/sheetnets.py lay/$S maps/$S v3,v4,m6,studio "$@"; do [ $? = 3 ] || exit 1; done && echo "MAPS $S"
