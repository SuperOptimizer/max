#!/bin/sh
# windbench.sh [-i] [-r ROUNDS (3)] [-n STEPS (12)] [-d DIR (out/bench)] [-a "NET'S OPTIONS"] ARM...: how long a training step of the winding net takes (-i: a read), arms in turns (A B C, B C A, ..), on made numbers.
# An ARM is NAME=PROGRAM[,VAR=VALUE..][,--OPTION=VALUE..]: a wind96, nwc's settings, options of its own. The numbers of an arm, over all its rounds:
#   step      ms from one step's end to the next: the fastest, a fifth, the median (the first three steps and the last are left out)
#   card      ms the card works on a step by nwc's own clock (NWC_HOSTTIME): step less card is what it stands still
#   loss      after the last step: two arms that should train alike must agree here (-i: the answers' mean size)
# CARD_LOCK: a folder made while an arm runs, where others time on the same card (one that exists is waited for). NWC_MCC, NWC_CACHE and the like are taken from the environment; what has to be compiled is compiled first, without the card.
R=3 N=12 D=out/bench I= A="--p 512 --net 24,64,96,128,160,192/1,2,2,2,2,2/0,2,2,1,1 --deep 192,192/2,3/1"
while getopts ir:n:d:a: o; do case $o in i) I=1 ;; r) R=$OPTARG ;; n) N=$OPTARG ;; d) D=$OPTARG ;; a) A=$OPTARG ;; *) exit 2 ;; esac; done; shift $((OPTIND - 1))
[ $# -gt 0 ] || { sed -n '2,7p' "$0" >&2; exit 2; }
export NWC_TUNE="${NWC_TUNE:-0}" NWC_SEARCH="${NWC_SEARCH:-0}" NWC_STORE_BF16="${NWC_STORE_BF16:-40}" NWC_HOSTTIME=1
mkdir -p "$D"; H=; trap '[ -z "$H" ] || rmdir "$CARD_LOCK"' EXIT; trap 'exit 1' INT TERM
go() { # NAME=PROGRAM,.. LOG [VAR=VALUE]
  s=${1#*=} g=$2 x=$3 e= q=; p=${s%%,*}; s=${s#"$p"}
  while [ -n "$s" ]; do s=${s#,}; v=${s%%,--*}; case $v in --*) ;; *) v=${s%%,*} ;; esac; s=${s#"$v"}; case $v in --*) q="$q ${v%%=*} ${v#*=}" ;; *) e="$e $v" ;; esac; done
  if [ -n "$I" ]; then q="$A --reads $N $q"; else q="$A --opt muon --steps $N $q"; fi
  # shellcheck disable=SC2086
  env $x $e timeout 600 "$p" time $q > "$g" 2>&1 || { echo "windbench: $1 failed, see $g" >&2; tail -n 3 "$g" >&2; return 1; }
}
for a in "$@"; do go "$a" "$D/dry.log" MCUDA_DRY=1 || exit 1; done
for a in "$@"; do : > "$D/${a%%=*}.all"; done
for r in $(seq "$R"); do for a in "$@"; do
  n=${a%%=*}
  if [ -n "$CARD_LOCK" ]; then until mkdir "$CARD_LOCK" 2>/dev/null; do sleep 3; done; H=1; fi
  go "$a" "$D/$n-$r.log" ""; f=$?
  if [ -n "$H" ]; then rmdir "$CARD_LOCK"; H=; sleep 4; fi   # (others get their turn)
  [ $f = 0 ] || exit 1
  cat "$D/$n-$r.log" >> "$D/$n.all"
done; a=$1; shift; set -- "$@" "$a"; done   # (another one begins: the first to run finds the card cooler, or hotter, than the rest)
printf '%-14s %8s %8s %8s %8s  %s\n' arm fastest fifth median card "$([ -n "$I" ] && echo 'answer' || echo "loss at $N")"
for a in "$@"; do n=${a%%=*}; awk -v n="$n" -v N="$N" '
  /^(step|read) / { k = $2 + 0; if (k > 3 && k < N) t[++c] = $(NF - 1) + 0; if (k == N) l = $4 }
  /device time of/ { for (i = 1; i <= NF; i++) if ($i == "us") d[++m] = $(i - 1) / 1000 }
  END { for (i = 2; i <= c; i++) for (j = i; j > 1 && t[j] < t[j - 1]; j--) { x = t[j]; t[j] = t[j - 1]; t[j - 1] = x }
        for (i = 1; i <= m; i++) if (i == 1 || d[i] < b) b = d[i]
        sub(/,$/, "", l); printf "%-14s %8.1f %8.1f %8.1f %8.1f  %s\n", n, t[1], t[int((c + 4) / 5)], t[int((c + 1) / 2)], b, l }' "$D/$n.all"; done
