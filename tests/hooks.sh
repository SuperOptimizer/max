#!/bin/sh
# hooks.sh [--words LIST] [--private] [CLONE]: once in every clone of this repository (CLONE: this one if not said; its worktrees have it too): what git does before each push.
# 1. The history that is pushed must begin where the other side's main begins, and an empty other side takes a single first commit and nothing else: so the history of another repository, a private one, never gets in here, by whatever branch or address.
# 2. tests/public.py looks at everything the push would bring (--private: not in this clone, whose other side is not public).
# LIST: private words, a file outside this repository (git config max.words)
set -e; T=$(cd "$(dirname "$0")/.." && pwd); W= P=
while :; do case $1 in --words) [ -f "$2" ] || { echo "no such file: $2" >&2; exit 1; }; W=$2; shift 2;; --private) P=1; shift;; *) break;; esac; done
cd "${1:-$T}"; H=$(cd "$(git rev-parse --git-common-dir)" && pwd)/hooks/pre-push; mkdir -p "$(dirname "$H")"
[ -z "$(git config core.hooksPath)" ] || { echo "core.hooksPath is set here: git would not read $H" >&2; exit 1; }
[ ! -e "$H" ] || grep -q "put here by tests/hooks.sh" "$H" || { echo "$H exists and is another's" >&2; exit 1; }
[ -z "$W" ] || git config max.words "$W"
if [ -n "$P" ]; then git config max.private true; else git config --unset max.private || :; fi
cat > "$H.new" <<'P'
#!/bin/sh
# put here by tests/hooks.sh, which says what it is for
I=$(cat); no() { echo "pre-push: $*. Nothing was pushed" >&2; exit 1; }; [ -n "$I" ] || exit 0   # (git itself refuses all that was asked for)
M=$(git ls-remote "$2" refs/heads/main) || no "$2 does not say what it holds"
M=$(echo "$M" | cut -c1-40); B=
[ -z "$M" ] || { git cat-file -e "$M^{commit}" 2> /dev/null || no "the other side's main has moved: git fetch first"; B=$(git rev-list --max-parents=0 "$M") || no "main's beginning is not to be found"; }
echo "$I" | { while read -r _ S _ _; do
    [ -n "$S" ] && [ "$S" != 0000000000000000000000000000000000000000 ] || continue
    if [ -z "$M" ]; then N=$(git rev-list --count "$S") && [ "$N" = 1 ] || no "the other side is empty and takes one first commit, not a history of $N"; continue; fi
    F=$(git rev-list --max-parents=0 "$S") || no "the beginning of $S is not to be found"
    for f in $F; do case $B in *$f*) ;; *) no "$S comes from the history of another repository (it begins at $f), which must not get into $2";; esac; done
done; } || exit 1
[ "$(git config max.private)" = true ] && exit 0
cd "$(git rev-parse --show-toplevel)" || exit 1; [ -f tests/public.py ] || no "tests/public.py is not there"
P=$(python3 -c "" 2> /dev/null && echo python3 || echo python)
echo "$I" | $P tests/public.py --push || exit 1
P
chmod +x "$H.new"; mv -f "$H.new" "$H"; echo "$H$([ -z "$P" ] || echo ' (only the history is looked at)')$([ -n "$(git config max.words)" ] || echo '; no list of private words')"
