#!/bin/sh
# ground.sh LIST OUT [judge]: every line of tools/flat/ground.txt cut by cut.py into OUT (judge: its judge lines, into OUT too). Two scrolls beside one another. PY, FLATBENCH, JOBS
cd "$(dirname "$0")/../.." || exit 1; L=$1 O=$2 k=$3; I=PHerc%s/representations/predictions/ink/reader-v3-v4-studio-%s
one() { s=$1 u=$2 c=$3; shift 3; ENOUGH=$c "${PY:-python3}" -u tools/flat/cut.py "$s" "$(printf "$I" "$s" "$u")" "$O" "$@" >> "$O/$s.log" 2>&1 || echo "$s FAILED" >> "$O/$s.log"; }
two() { s=$2 u=$3 c=$4; shift 4; NOLEARN=1 PICK=$c "${PY:-python3}" -u tools/flat/cut.py "$s" "$(printf "$I" "$s" "$u")" "$O" "$@" >> "$O/$s.log" 2>&1 || echo "$s FAILED" >> "$O/$s.log"; }
mkdir -p "$O"; n=0
while read -r a b; do
  case $a in "#"*|"") continue;; judge) [ "$k" = judge ] || continue; two judge $b & ;; *) [ "$k" = judge ] && continue; one "$a" $b & ;; esac
  n=$((n + 1)); [ $((n % ${BESIDE:-2})) = 0 ] && wait
done < "$L"
wait; echo GROUNDDONE
