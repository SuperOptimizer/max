#!/usr/bin/env bash
# public.sh [COMMIT] | --push: this repository is public, and so is every push at once. Is there anything in it that must not be? Code 1 if so, a line for each place (never the words themselves).
# COMMIT (HEAD): every file of its tree and its message. --push: what git tells a pre-push hook on its standard input: the tree that is pushed, and of every commit that is new its message, its author and each file it changed.
# Private words lie in a list of their own outside this repository: PUBLIC_WORDS names it, or git config max.words (tests/hooks.sh --words). Its lines: "kind <tab> word <tab> what may stand right before it"; "free <tab> word": allowed as a home or an address;
# "key <tab> ~/file": its long words; "re <tab> what it is <tab> regular expression <tab> files in which it may stand (names with *, by commas)". Without the list that part is left out, and it says so. sh tests/hooks.sh puts this before every push.
set -u -o pipefail; export LC_ALL=C; cd "$(dirname "$0")/.." || exit 2; T=$(mktemp -d) || exit 2; trap 'rm -r "$T"' EXIT
die() { echo "public: $*: nothing was looked at to its end" >&2; exit 2; }
L=${PUBLIC_WORDS:-$(git config max.words)}; L=${L/#\~/$HOME}; N=0; free=; W=(); X=(); F=(); : > "$T/keys"
rule() { W+=("$1"); X+=("$2"); F+=("$3"); }   # what it is, expression, files in which it may stand
if [ -z "$L" ]; then echo "public: no list of private words is named (PUBLIC_WORDS, git config max.words): that part is left out"; else [ -f "$L" ] || die "the list of private words is not at its place"
  while IFS= read -r l || [ -n "$l" ]; do l=${l%$'\r'}; case $l in ''|'#'*) continue;; esac
    k=${l%%$'\t'*}; r=${l#*$'\t'}; a=${r%%$'\t'*}; b=; c=; case $r in *$'\t'*) b=${r#*$'\t'}; c=${b#*$'\t'}; [ "$c" != "$b" ] || c=; b=${b%%$'\t'*};; esac; N=$((N + 1))
    case $k in
      re) rule "$a" "$b" "$c";;
      free) free="$free|\\Q$a\\E";;
      key) f=${a/#\~/$HOME}; [ ! -f "$f" ] || tr -s ' \t\r\n:=' '\n' < "$f" | awk 'length >= 20' >> "$T/keys";;
      *) [ -n "$a" ] && rule "$k" "(?i)${b:+(?<!\\Q$b\\E)}\\Q$a\\E" "tests/spot.py";;
    esac; done < "$L"; fi
rule "a home folder" "(?i)(?:(?<![\\w.}\$*)-])/home/|(?:(?<![\\w.}\$*)-])|\\b[a-z]:|/[a-z])[/\\\\]+Users[/\\\\]+)(?!(?:runner|runneradmin|conda|vsts|builder|user|myuser|u|root|x+$free)(?![\\w.-]))[a-z0-9][\\w.-]*" "tests/spot.py"
rule "a mail address" "(?i)(?<![\\w.%+-])(?!git@github|[\\w.%+-]*no-?reply|[\\w.%+-]+@example\\.|[\\w.%+-]+@ssh\\d*\\.vast\\.ai$free)[a-z0-9][\\w.%+-]{0,63}@(?![a-z0-9.-]*noreply)(?:[a-z0-9-]+\\.)+(?:com|org|net|edu|gov|io|dev|me|ai|de|uk)\\b" "tests/spot.py"
rule "a key" "(?<![\\w+/-])(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\\w{20,}|rpa_[A-Z0-9]{30,}|sk-ant-[\\w-]{20,}|AKIA[0-9A-Z]{16})|BEGIN [A-Z ]*PRIVATE KEY-----|X-Amz-Signature=[0-9a-f]{20,}|ssh-(?:rsa|ed25519) AAAA[\\w+/]{20,}" "tests/spot.py,tools/rent/names.py,tests/public.sh"
rule "an address" "(?<![\\d.])(?!(?:0|10|127|169\\.254|192\\.168|255|172\\.(?:1[6-9]|2\\d|3[01]))\\.)(?:\\d{1,3}\\.){3}\\d{1,3}(?::\\d{4,5}\\b|(?= -p ?\\d))|\\bssh\\d+\\.vast\\.ai\\b(?=.{0,20}\\d{5})|-p \\d{5} root@|root@(?:\\d{1,3}\\.){3}\\d{1,3}" "tests/spot.py,tests/public.sh"
rule "it says that it is private" "(?i)(?:leaves?|stays? in|remains? in) th(?:is|e) re""po\\b" "tests/spot.py"
NAMES='(^|/)(\.env|id_(rsa|ed25519)|credentials[^/]*|settings\.local\.json|\.claude)(/|$)|\.pem$|(^|/)docs/(?!(README|unroll|flat-ink|ink3d|labels|fibres|forbidden|rent)\.md$)'
bad=0; files=0; say() { bad=$((bad + 1)); printf 'PRIVATE\t%s\t%s\t%s\n' "$1" "$2" "$3"; }
hit() { # where what: lines "place" from standard input
  while IFS= read -r p; do say "$1" "$p" "$2"; done < "$T/hit"; }
look() {   # COMMIT [PATHS FILE, one name a line]: the files of its tree, or only those
  local c=$1 i f rc P=(); if [ $# -gt 1 ]; then [ -s "$2" ] || return 0; cp "$2" "$T/list"; else git ls-tree -r --name-only --full-tree "$c" > "$T/list" || die "git"; fi
  files=$((files + $(wc -l < "$T/list"))); grep -P "$NAMES" "$T/list" > "$T/hit"; [ $? -lt 2 ] || die "grep"; hit "${c:0:7}" "a file that is not for this repository"
  for i in "${!X[@]}"; do P=(":(top)*"); IFS=, read -ra f <<< "${F[i]}"; for p in "${f[@]}"; do [ -z "$p" ] || P+=(":(top,exclude)$p"); done
    git grep -a -n -P -e "${X[i]}" "$c" -- "${P[@]}" > "$T/raw" 2> "$T/err"; rc=$?; [ $rc -lt 2 ] && [ ! -s "$T/err" ] || die "git grep (${W[i]}): $(head -c 200 "$T/err")"
    sed "s/^[^:]*:\\([^:]*:[0-9]*\\):.*/\\1/" "$T/raw" | awk -F: 'NR==FNR{L[$0]=1;next} ($1 in L)&&!($1 in S){S[$1]=1;print}' "$T/list" - > "$T/hit"; hit "${c:0:7}" "${W[i]}"
    grep -P -e "${X[i]}" "$T/list" > "$T/raw"; [ $? -lt 2 ] || die "grep"; while IFS= read -r p; do ok=; for q in "${f[@]}"; do [ -n "$q" ] && case $p in $q) ok=1;; esac; done; [ -n "$ok" ] || say "${c:0:7}" "a file name" "${W[i]}"; done < "$T/raw"
  done
  if [ -s "$T/keys" ]; then git grep -a -n -i -F -f - "$c" -- ':(top)*' < "$T/keys" > "$T/raw"; [ $? -lt 2 ] || die "git grep (keys)"; sed "s/^[^:]*:\\([^:]*:[0-9]*\\):.*/\\1/" "$T/raw" > "$T/hit"; hit "${c:0:7}" "a key of ours"; fi
}
message() { local c=$1 i; git log -1 --format='%an <%ae>%n%cn <%ce>%n%B' "$c" > "$T/msg" || die "git"; for i in "${!X[@]}"; do grep -q -P -e "${X[i]}" "$T/msg"; case $? in 0) say "${c:0:7}" "its message or author" "${W[i]}";; 1) ;; *) die "grep (${W[i]})";; esac; done; [ ! -s "$T/keys" ] || ! grep -q -i -F -f "$T/keys" "$T/msg" || say "${c:0:7}" "its message" "a key of ours"; }
n=0; if [ "${1:-}" = --push ]; then
  while read -r _ sha _ old; do case $sha in ''|0000000000000000000000000000000000000000) continue;; esac
    look "$sha"; not=(); case $old in ''|0000000000000000000000000000000000000000) ;; *) ! git cat-file -e "$old" 2> /dev/null || not=("^$old");; esac
    for c in $(git rev-list "$sha" ${not[@]+"${not[@]}"} --not --remotes=origin); do n=$((n + 1)); message "$c"; git -c core.quotepath=off diff-tree -r -m --root --no-commit-id --no-renames --diff-filter=AMT --name-only "$c" | sort -u > "$T/changed" || die "git"; look "$c" "$T/changed"; done
  done
else c=$(git rev-parse --verify "${1:-HEAD}^{commit}") || exit 2; look "$c"; message "$c"; n=1; fi
[ $bad = 0 ] && echo "public: ok: $files files, $n messages, $N lines of private words" && exit 0
echo "public: $bad places must not go out: $files files, $n messages. Mend it, and make the commits that hold it anew (git reset --soft origin/main; git commit): each of them would be public"; exit 1
