#!/bin/sh
# solve.sh: builds tests/solve.c and runs it on out/uw (sh build.sh uw first). MCCDIR: our compiler
set -u; cd "$(dirname "$0")/.." || exit 2; X=; case $(uname -s) in Linux) ;; *) X=.exe;; esac; T=$(mktemp -d out/slv.XXXXXX) || exit 2; trap 'rm -r "$T"' EXIT
"$MCCDIR/mcc$X" -std=c23 -Wall -Wextra -O2 -o "$T/t$X" tests/solve.c -lm || exit 2; U="out/uw$X"; [ -z "$X" ] || U=$(echo "$U" | tr / '\\'); "$T/t$X" "$U" "$T"
