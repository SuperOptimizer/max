#!/bin/sh
# rent.sh: tools/rent/rent.sh against a stand-in for curl (nothing is rented): the list, the limit, giving back, and what it refuses
set -u; R=$(cd "$(dirname "$0")/.." && pwd)/tools/rent/rent.sh; T=$(mktemp -d) || exit 2; trap 'rm -r "$T"' EXIT; bad=0
mkdir "$T/bin"; echo secretkey > "$T/key"; echo "ssh-x AAAA" > "$T/pub"; export VAST_KEY_FILE="$T/key" SSH_PUB="$T/pub" T PATH="$T/bin:$PATH"; unset RENT_MAX
cat > "$T/bin/curl" <<'C'
#!/bin/sh
cat > /dev/null; echo "$*" >> "$T/calls"
case "$*" in *"DELETE"*) echo gone > "$T/gone"; echo '{"success": true}';; *bundles/*) echo '{"offers": [{"ask_contract_id": 77, "num_gpus": 1, "dph_total": 0.5}]}';;
  *instances/*) [ -e "$T/broken" ] && { echo '{"error": "busy"}'; exit; }; printf '{"instances": ['; [ -e "$T/gone" ] || printf '{"id": 5, "x": {"id": 9, "label": "no"}, "label": "a \\"q\\", {b", "ports": [{"id": 7}], "dph_total": 0.25, "ssh_host": null}, '; echo '{"id":6,"label":"b","dph_total":1.0}]}';; esac
C
chmod +x "$T/bin/curl"; t() { w=$1 c=$2; shift 2; o=$(sh "$R" "$@" 2>&1 < /dev/null); r=$?; { [ $r = "$c" ] && echo "$o" | grep -q -- "$w"; } || { bad=1; echo "FAILED: $* : code $r: $o"; }; }
t "2 machines, 1.250 dollars" 0 list; t "^77	1	0.5" 0 offers "RTX 5090"; t "set RENT_MAX" 2 take 77 x 1; export RENT_MAX=1.5; t "over the limit" 1 take 77 x 1; t "a label is" 2 take 77 'x"y' 1; t "not a number" 2 give 5x
grep -q PUT "$T/calls" && { bad=1; echo "FAILED: something was rented"; }; grep -q secretkey "$T/calls" && { bad=1; echo "FAILED: the key stood among the arguments"; }
touch "$T/broken"; t "could not be read" 1 list; t "could not be read" 1 give 5; t "could not be read" 1 take 77 x 1; rm "$T/broken" "$T/gone"; t "5 is gone" 0 give 5; t "1 machines, 1.000" 0 list
[ $bad = 0 ] && echo "rent: ok"; exit $bad
