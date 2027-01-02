#!/bin/sh
# reserved.sh: builds src/reserved.c's test, and the program itself on a list of one (sh build.sh reserved first). MCCDIR: our compiler
set -u; cd "$(dirname "$0")/.." || exit 2; T=$(mktemp -d out/rsv.XXXXXX) || exit 2; trap 'rm -r "$T"' EXIT; X=; H=linux-x64; case $(uname -s) in Linux) ;; *) X=.exe H=windows-x64;; esac
"$MCCDIR/mcc$X" -std=c23 -Wall -Wextra -O2 -D_GNU_SOURCE -isystem "$MCCDIR/$H/ext/include" -o "$T/t$X" tests/reserved.c -L"$MCCDIR/$H/ext/lib" -lzstd || exit 2
mkdir "$T/v"; "$T/t$X" data/reserved.tsv "$T/v" || exit 1
i() { printf 'a\t/x/20250821151531-9um.zarr/0\t-\t-\t-\t1\t9.362\tscroll:%s 20250821151531 x\t-\t1\n' "$1" > "$T/l"; "out/reserved$X" data/reserved.tsv "$T/l" > "$T/o"; r=$?; [ $r = "$2" ] || { echo "FAILED: $1: code $r: $(cat "$T/o")"; exit 1; }; }
i PHerc0841 0; i PHerc1203 1; : > "$T/l"; "out/reserved$X" data/reserved.tsv "$T/l" 2> /dev/null; [ $? = 2 ] || { echo "FAILED: an empty list"; exit 1; }; echo ok
