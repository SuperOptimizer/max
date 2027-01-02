#!/bin/sh
# machine.sh SCROLL [PART] [windvol.py's options]: on a rented Linux machine, from the unpacked package (tools/windvol, tools/readwind.py, data/reserved.tsv, out/uw and out/vcget built for any AVX2 processor, turnoff/): Python's libraries, then the whole
# way from the published strip and votes to the folder that is ready to be sent. It ends with "READY FOLDER ..", or "SET ASIDE" when every ink map says that the count slipped (code 3), or "FAILED"; begun again with the same words it goes on where it was.
# It asks for no login and sends nothing: who uploads gives the login over ssh's stdin afterwards. Work lies in $ROOT (/root/windvol-work); times of all steps in $ROOT/SCROLL-PART/times.tsv
# NEEDS: memory 32 GB free at the least (the count over the whole scroll takes up to 30), 64 for whole slabs of most scrolls; less than a slab takes and it is cut in 2, 3 or 4 parts, up to 1.8 times the work; disk 35 to 160 GB (it says how much before
# it fetches); 24 to 32 fast threads; a card is used for one step if there is one with 3 GB free (RTX 50 series tried), without it that step runs on the processors. 5 to 70 GB come down for a scroll.
set -e; cd "$(dirname "$0")/../.."; H=$(pwd); R=${ROOT:-/root/windvol-work}; mkdir -p "$R"; V=$R/v
command -v python3 > /dev/null && command -v curl > /dev/null && python3 -c 'import venv, ensurepip' 2> /dev/null || { export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq --no-install-recommends python3 python3-venv curl ca-certificates > /dev/null; }
[ -f "$V/ok" ] || { python3 -m venv "$V"; "$V/bin/pip" -q install --no-cache-dir -r requirements.txt; touch "$V/ok"; }
S=$1; shift; r=0; S2=; [ -d turnoff ] && S2="--slide $H/turnoff"
# shellcheck disable=SC2086
"$V/bin/python3" tools/windvol/windvol.py "$R" "$S" "$@" --uw "$H/out/uw" $S2 || r=$?
[ $r = 3 ] && echo "SET ASIDE: $S: the ink says that the count slipped (add --anyway to make it all the same)"; exit $r
