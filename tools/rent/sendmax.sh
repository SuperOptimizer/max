# sendmax.sh OUT.tgz [-- SEND..]: this repo as a rented machine may have it: the tree of HEAD without docs, lab, tests and what names people, written anew without our names (names.py --clean), then looked at HERE. names.py leaves out and refuses docs, ink/private, files that say they are private, and the words in tables that tell which columns are meant. Only if it says CLEAN is OUT.tgz left there and SEND called with it as its input, e.g.
#   sh tools/rent/sendmax.sh /tmp/max.tgz -- ssh -p PORT root@HOST 'cat > /root/max.tgz'
# WHAT="tools/bench tools/atlas data": only these folders (a machine gets what its job needs).
# Otherwise OUT.tgz is deleted, nothing is sent and the code is 1. No git archive and no folder of this repo goes to a rented machine any other way (two once did, with paths of the computer at home and private documents in them; the check's faults stood above the last lines that were looked at. So: the sending hangs on this script's one word)
set -u; cd "$(dirname "$0")/../.." || exit 1; O=$1; shift; [ "${1:-}" = -- ] && shift; S=${SPOT:-$HOME/win/spot}; V=$S/venv/Scripts/python.exe; [ -e "$V" ] || V=$S/venv/bin/python; m() { command -v cygpath > /dev/null && cygpath -m "$1" || echo "$1"; }
T=$(mktemp -d) || exit 1; trap 'rm -f "$T/a.tar" "$T/b.tgz"; rmdir "$T"' EXIT
git archive --format=tar -o "$(m "$T/a.tar")" HEAD -- ${WHAT:-.} ':(exclude)docs' ':(exclude)lab' ':(exclude)tests' ':(exclude)tools/p4two' ':(exclude)tools/bench/fib' ':(exclude)data/atlas-30k-card.md' ':(exclude)*CLAUDE.md' || exit 1
"$V" -I tools/rent/names.py "$(m "$S/words.tsv")" --clean "$(m "$T/b.tgz")" "$(m "$T/a.tar")" > /dev/null 2>&1; R=$("$V" -I tools/rent/names.py "$(m "$S/words.tsv")" "$(m "$T/b.tgz")" 2>&1)
echo "$R" | sed 's/https[^ ]*/LINK/g' | cut -c1-200
if ! echo "$R" | grep -q "^CLEAN" || echo "$R" | grep -q "^REFUSED"; then echo "NOT SENT"; exit 1; fi
cp "$T/b.tgz" "$O" && echo "CLEAN $(sha256sum < "$O" | cut -c1-64) $O"; [ $# = 0 ] || { "$@" < "$O" && echo SENT; }
