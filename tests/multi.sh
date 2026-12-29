#!/bin/sh
# multi.sh DIR: the trainer's plumbing for several volumes, on tests/mkmulti.py's volumes (arithmetic on the CT, no ink). Labels that say what the teacher
# says must train to the same losses, digit for digit; a volume trained on everywhere is refused as --val; shares, clipping and the held-out score work.
M=$1; T="--p 96 --warmup 20 --save 100 --workers 4"; F="$(printf '\t')"
one() { n=$1; shift; mkdir -p "$M/$n"; for f in last.nwc train.tsv val.tsv score.tsv; do rm -f "$M/$n/$f"; done; out/train "$@" $T > "$M/$n/log" 2>&1; }
same() { [ "$(cut -f2 "$M/$1/train.tsv")" = "$(cut -f2 "$M/$2/train.tsv")" ] && echo "ok: $3" || { echo "FAILED: $3"; bad=1; }; }
bad=0
# near: the two runs are different graphs (one reads labels), and in bf16 their rounding differs: .00016 at most in 40 steps, .00008 in 20 (5080, 2026-12-24; the same before and after --clipk). Twice
# that is allowed. In fp8 they agree digit for digit, and must
near() { if [ "$NWC_ACT" = fp8 ]; then same "$1" "$2" "$3"; else paste "$M/$1/train.tsv" "$M/$2/train.tsv" | awk -v t="$3" '{ d = $2 - $12; d = d < 0 ? -d : d; if (d > m) m = d } END { b = !NR || m > .00032; print (b ? "FAILED" : "ok") ": " t " (within .00032: " m + 0 ")"; exit b }' || bad=1; fi; }
one t "$M/a.tsv" "$M/t" --steps 40
one h "$M/ahalf.tsv" "$M/h" --steps 40;   near t h "teacher, and labels where they agree with it: the same losses"
one u "$M/aunk.tsv" "$M/u" --steps 40;    one v "$M/aunk2.tsv" "$M/v" --steps 40;   same u v "labels alone with a third unknown: their weight cancels, so nothing else counts"
mkdir -p "$M/m"; out/train "$M/b.tsv" "$M/m" $T --dry 60 2> "$M/m.dry" && awk -F"$F" '$8 > .002 {n++} END {print (n == NR ? "ok" : "FAILED") ": every crop of labels alone holds some: " n " of " NR}' "$M/m/dry.tsv"
one m "$M/both.tsv" "$M/m" --steps 300 --clip 1 --val "$M/val.tsv" --valevery 100 --valn 6
awk -F"$F" '{n[$6]++} END {s = n["a"] / (n["a"] + n["b"]); print (s > .74 && s < .76 ? "ok" : "FAILED") ": shares 3 to 1: " n["a"] " and " n["b"]}' "$M/m/train.tsv"
awk -F"$F" 'END {print (NR == 3 && $5 > .8 ? "ok" : "FAILED") ": the held-out score, AUC " $5}' "$M/m/val.tsv"
one r "$M/both.tsv" "$M/r" --steps 5 --val "$M/a.tsv" && { echo "FAILED: a volume trained on was scored as held out"; bad=1; } || echo "ok: refused:" $(tail -1 "$M/r/log")
one f "$M/a.tsv" "$M/f" --steps 5 --from "$M/m/last.nwc" --skip 1000
awk -F"$F" 'NR == 1 {print ($2 < 1 ? "ok" : "FAILED") ": --from a trained net starts at loss " $2}' "$M/f/train.tsv"
exit $bad
