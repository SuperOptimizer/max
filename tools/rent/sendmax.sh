#!/bin/sh
# sendmax.sh OUT.tgz PATH.. [-- SEND..]: these files and folders of this repo, as HEAD has them, as a rented machine may have them. Every file is looked at by `names` (mcc -std=gnu23 -O2 tools/rent/names.c -o out/names) before it is packed;
# one that is refused ends it: no OUT.tgz, nothing sent, code 1. Documents, tests and lab never go along. Tables (.tsv, .csv) are refused by rule: one that a job needs is read by a person first and sent by itself.
#   sh tools/rent/sendmax.sh /tmp/max.tgz src tools/bench build.sh -- sh tools/rent/rent.sh ssh ID 'cat > /root/max.tgz'
# PUBLIC_WORDS: our list of words that must not go out (outside the repo).
set -u; O=$1; shift; case $O in /*|?:*) ;; *) O=$PWD/$O;; esac; cd "$(dirname "$0")/../.." || exit 1; P=; while [ $# -gt 0 ] && [ "$1" != -- ]; do P="$P $1"; shift; done; [ "${1:-}" = -- ] && shift
[ -n "$P" ] && [ -s "${PUBLIC_WORDS:-}" ] || { echo "sendmax.sh: name what shall go, and set PUBLIC_WORDS" >&2; exit 2; }
N=$PWD/out/names; [ -x "$N" ] || N=$N.exe; [ -x "$N" ] || { echo "first: mcc -std=gnu23 -O2 tools/rent/names.c -o out/names" >&2; exit 2; }
T=$(mktemp -d) || exit 1; trap 'rm -rf "$T"' EXIT
git archive --format=tar HEAD -- $P ':(exclude)docs' ':(exclude)lab' ':(exclude)tests' ':(exclude)*CLAUDE?md' | tar -C "$T" -xf - || exit 1
(cd "$T" && find . -type f | sed 's/^\.\///' | xargs "$N" "$PUBLIC_WORDS") > "$T.out" 2>&1; c=$?; grep -v "^CLEAN" "$T.out" | cut -c1-200; n=$(grep -c "^CLEAN" "$T.out"); rm "$T.out"
[ $c = 0 ] && [ "$n" -gt 0 ] || { echo "NOT SENT"; exit 1; }
tar -C "$T" --owner=0 --group=0 --numeric-owner -czf "$T.tgz" . && mv "$T.tgz" "$O" && echo "CLEAN, $n files: $(sha256sum < "$O" | cut -c1-64) $O" || exit 1
[ $# = 0 ] || { "$@" < "$O" && echo SENT; }
