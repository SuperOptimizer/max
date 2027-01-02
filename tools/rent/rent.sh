#!/bin/sh
# rent.sh: machines from vast.ai by hand, with curl and ssh alone. The key is read from $VAST_KEY_FILE (~/vastai) and never printed.
#   rent.sh offers GPU [N [GB [DISK]]]     the cheapest verified offers on demand with N (1) cards named GPU ("RTX 5090") of GB (15) memory or more and DISK (80) GB:
#                                          id, cards, $/h, processors, memory MB, MB/s down, $/GB down and up, reliability, driver, place
#   rent.sh take OFFER LABEL HOURS [IMAGE] rents it, gives it our public ssh key ($SSH_PUB), waits until it answers and sets its end: it destroys itself after HOURS
#   rent.sh list                           what runs: id, label, state, card, $/h, ssh; last the sum an hour
#   rent.sh ssh ID [CMD]                   a command (or what stands on standard input) on it
#   rent.sh check ID                       is it sound? processors, memory, disk, line, and every card: its memory, its sums, its copies, its heat (check.sh, cardtest.cu). `take` does it too and gives a bad one back at once
#                                          (it needs the built cardtest, $CARDTEST or beside this file; the marks are in the environment: see check.sh. CHECK=no: without)
#   rent.sh end ID HOURS                   its end, counted from now
#   rent.sh give ID                        gives it back: all on it is gone. Looks again until the list no longer shows it
# DISK (80): GB of disk to rent. A limit: $RENT_MAX dollars an hour for all machines together; `take` refuses what would go over it, and refuses to work without it.
set -u; A=https://console.vast.ai/api/v0; DISK=${DISK:-80}; HERE=$(cd "$(dirname "$0")" && pwd); CT=${CARDTEST:-$HERE/cardtest}
api() { k=$(tr -d '\r\n ' < "${VAST_KEY_FILE:-$HOME/vastai}") || exit 1; m=$1 p=$2; shift 2   # (the key goes to curl over its standard input: not seen in the list of programs)
  printf 'header = "Authorization: Bearer %s"\n' "$k" | curl -s -m 60 -K - -H 'Content-Type: application/json' -X "$m" "$@" "$A/$p"; }
# the JSON objects that stand in the answer's list, a line each with the keys wanted, in order, with tabs; what lies deeper in them is passed over. Code 1 if the answer holds no list
pick() { LC_ALL=C awk -v ks="$1" 'BEGIN { n = split(ks, k, " ") } { t = t $0 " " } END { L = length(t); i = 1; while (i <= L) { c = substr(t, i, 1)
  if (c == "\"") { j = i + 1; while (j <= L && (d = substr(t, j, 1)) != "\"") j += d == "\\" ? 2 : 1; s = substr(t, i + 1, j - i - 1); i = j + 1; if (want != "") { if (D == 3) v[want] = s; want = "" } else if (match(substr(t, i, 20), /^ *:/)) { want = s; i += RLENGTH } continue }
  if (c == "{" || c == "[") { D++; if (c == "[" && D == 2) seen = 1; if (D == 3) split("", v); want = "" }
  else if (c == "}" || c == "]") { if (D == 3) { s = ""; for (q = 1; q <= n; q++) s = s (q > 1 ? "\t" : "") (k[q] in v ? v[k[q]] : "-"); print s } D--; want = "" }
  else if (want != "" && c != " " && c != ",") { match(substr(t, i, 60), /^[^],} ]+/); if (D == 3) v[want] = substr(t, i, RLENGTH); want = ""; i += RLENGTH; continue }
  i++ } exit !seen }'; }
list() { api GET instances/ | pick "id label actual_status gpu_name dph_total ssh_host ssh_port"; }
on() { i=$1; shift; a=$(list | awk -F'\t' -v i="$i" '$1 == i && $6 != "null" && $7 != "null" { print $7, "root@" $6 }'); [ -n "$a" ] || { echo "no address yet for $i" >&2; return 1; }
  ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -p $a "$@"; }
# 0: good; 1: something is BAD; 2: it could not be tried
check() { [ -s "$CT" ] || { echo "no cardtest at $CT: see tools/rent/cardtest.cu" >&2; return 2; }
  tar -C "$(dirname "$CT")" -cf - "$(basename "$CT")" -C "$HERE" check.sh | on "$1" "mkdir -p /root/rentcheck && tar -C /root/rentcheck -xf - && chmod +x /root/rentcheck/cardtest" || return 2
  on "$1" "CARDS=${CARDS:-1} CORES=${CORES:-4} MEM_GB=${MEM_GB:-16} DISK_GB=${DISK_GB:-20} DISK_MBS=${DISK_MBS:-300} NET_MBS=${NET_MBS:-40} COPY_GBS=${COPY_GBS:-3} DROP=${DROP:-.85} SECS=${SECS:-20} sh /root/rentcheck/check.sh" | tee "${TMPDIR:-/tmp}/check.$1"
  case $(tail -n 1 "${TMPDIR:-/tmp}/check.$1") in GOOD) return 0;; NOT*) return 1;; *) return 2;; esac; }
num() { case $1 in ''|*[!0-9]*) echo "rent.sh: not a number: $1" >&2; exit 2;; esac; }
case ${1:-} in
offers) n=${3:-1}; num "$n"; num "${4:-15}"; num "${5:-80}"
  api POST bundles/ -d "{\"gpu_name\":{\"in\":[\"$2\"]},\"num_gpus\":{\"eq\":$n},\"gpu_ram\":{\"gte\":${4:-15}000},\"disk_space\":{\"gte\":${5:-80}},\"rentable\":{\"eq\":true},\"verified\":{\"eq\":true},\"reliability2\":{\"gte\":0.98},\"type\":\"on-demand\",\"order\":[[\"dph_total\",\"asc\"]],\"limit\":20,\"allocated_storage\":${5:-80}}" |
    pick "ask_contract_id num_gpus dph_total cpu_cores_effective cpu_ram inet_down inet_down_cost inet_up_cost reliability2 driver_version geolocation";;
take) num "$2"; num "$4"; [ -n "${RENT_MAX:-}" ] || { echo "set RENT_MAX, dollars an hour for all machines" >&2; exit 2; }; P=${SSH_PUB:-$HOME/.ssh/id_ed25519.pub}; [ -s "$P" ] || { echo "no public key $P" >&2; exit 2; }
  case $3 in *[!A-Za-z0-9._-]*) echo "a label is letters, digits, . _ -" >&2; exit 2;; esac
  c=$(api POST bundles/ -d "{\"ask_contract_id\":{\"eq\":$2},\"type\":\"on-demand\",\"allocated_storage\":$DISK}" | pick dph_total); [ -n "$c" ] || { echo "the offer is gone" >&2; exit 1; }
  l=$(list) || { echo "the list could not be read" >&2; exit 1; }; echo "$l" | awk -F'\t' -v c="$c" -v m="$RENT_MAX" '{ s += $5 } END { printf "now %.3f, this one %.3f, limit %.2f dollars an hour\n", s, c, m; exit s + c > m }' || { echo "over the limit: not rented" >&2; exit 1; }
  r=$(api PUT "asks/$2/" -d "{\"client_id\":\"me\",\"image\":\"${5:-ubuntu:24.04}\",\"disk\":$DISK,\"label\":\"$3\",\"runtype\":\"ssh_direct\"}"); i=$(echo "$r" | grep -oE '"new_contract": *[0-9]+' | grep -oE '[0-9]+'); [ -n "$i" ] || { echo "not rented: $(echo "$r" | cut -c1-200)" >&2; exit 1; }
  echo "rented: $i"; api POST "instances/$i/ssh/" -d "{\"ssh_key\":\"$(cut -d' ' -f1,2 "$P")\"}" > /dev/null
  n=0; until on "$i" true 2> /dev/null; do n=$((n + 1)); [ $n -lt 60 ] || { echo "$i does not answer after ten minutes: look at it, or: rent.sh give $i" >&2; exit 1; }; sleep 10; done
  # its own key, which opens this one machine only, lets it destroy itself; the end stands in a file, so it holds though our computer is off
  on "$i" "END=$(($(date +%s) + $4 * 3600)) sh -s" <<'R' || { echo "$i has NO end of its own: rent.sh give $i" >&2; exit 1; }
command -v curl > /dev/null || { apt-get update -qq; apt-get install -y -qq curl; } > /dev/null 2>&1
umask 077; tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' > /root/.self; . /root/.self; echo "$END" > /root/deadline
cat > /root/watch.sh <<'W'
#!/bin/sh
. /root/.self
while :; do d=$(cat /root/deadline); case $d in ''|*[!0-9]*) d=0;; esac
  [ "$(date +%s)" -lt "$d" ] || printf 'header = "Authorization: Bearer %s"\n' "$CONTAINER_API_KEY" | curl -s -K - -X DELETE "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"
  sleep 60; done
W
nohup setsid sh /root/watch.sh > /dev/null 2>&1 &
c=$(printf 'header = "Authorization: Bearer %s"\n' "$CONTAINER_API_KEY" | curl -s -K - -o /dev/null -w '%{http_code}' "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"); [ "$c" = 200 ] || { echo "its own key does not work ($c)"; exit 1; }
echo "destroys itself at $(date -u -d "@$END" +%FT%RZ)"
R
  [ "${CHECK:-yes}" = no ] && exit 0; check "$i"; case $? in 0) ;; 1) echo "$i is not good: given back" >&2; sh "$0" give "$i"; exit 1;; *) echo "$i could NOT be tried: look at it before you trust it" >&2; exit 3;; esac;;
check) num "$2"; check "$2";;
list) l=$(list) || { echo "the list could not be read" >&2; exit 1; }; echo "$l" | awk -F'\t' '{ print; s += $5 } END { printf "%d machines, %.3f dollars an hour\n", NR, s }';;
ssh) num "$2"; i=$2; shift 2; on "$i" "${@:-sh -s}";;
end) num "$2"; num "$3"; on "$2" "echo $(($(date +%s) + $3 * 3600)) > /root/deadline.new && mv /root/deadline.new /root/deadline && date -u -d @\$(cat /root/deadline) +%FT%RZ";;   # (by a rename: an empty file would end it at once)
give) num "$2"; n=0; while api DELETE "instances/$2/" > /dev/null; l=$(list) || { echo "the list could not be read: look again" >&2; exit 1; }; echo "$l" | grep -q "^$2	"; do n=$((n + 1)); [ $n -lt 12 ] || { echo "$2 is STILL there" >&2; exit 1; }; sleep 5; done; echo "$2 is gone";;
*) sed -n '2,10p' "$0"; exit 2;;
esac
