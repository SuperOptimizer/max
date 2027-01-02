#!/bin/sh
# names.sh PROGRAM: tools/rent/names.c on planted faults, one for each rule (made-up words, put together here so that this file holds none), and on clean files
set -u; N=$1; T=$(mktemp -d) || exit 2; trap 'rm -r "$T"' EXIT; cd "$T" || exit 2; HOME=$T; export HOME; unset USERPROFILE; bad=0; k=0; A=@
printf 'account\tqwertzuser\nfirst name\tbalduin\tking \nstore\tteststore/things\nfree\tpublicguy\nkey\t~/k1\n' > w; echo "token = planted0123456789abcdefghij" > k1
no() { k=$((k + 1)); o=$("$N" w "$2" 2>&1); c=$?; if [ $c != 1 ] || ! echo "$o" | grep -q "^REFUSED	.*$1"; then bad=$((bad + 1)); echo "NOT refused ($1), code $c: $o"; fi; if echo "$o" | grep -qi "qwertz\|balduin\|teststore\|planted0\|someone"; then bad=$((bad + 1)); echo "a word was printed ($1)"; fi; }
yes() { k=$((k + 1)); o=$("$N" w "$1" 2>&1) || { bad=$((bad + 1)); echo "refused, though clean: $o"; }; }
p() { printf -- "$2" > f.c; no "$1" f.c; }   # rule, text
r() { head -c "$1" /dev/zero | tr '\0' "$2"; }
p account 'int a; // by QwertzUser\n'; p "first name" 'x\nhello Balduin\n'; p store 'put to teststore/things\n'; p "a key of ours" 'k = PLANTED0123456789abcdefghij;\n'
p "a home folder" "cd /ho""me/someone/x\n"; p "a home folder" 'C:\\\\Us''ers\\\\someone\\\\x\n'; p "a home folder" 'f = /c/Us''ers/someone\n'; p "a mail address" "write to someone${A}place.org now\n"
for w in "hf""_$(r 32 a)" "ghp""_$(r 36 b)" "github_""pat_$(r 22 c)" "rpa""_$(r 30 D)" "sk-""ant-$(r 24 e)" "AK""IA$(r 16 F)" "X-Amz-""Signature=$(r 24 0)" "ssh-""ed25519 AA""AA$(r 24 g)" "-----BEGIN PRIVATE"" KEY-----"; do p "a key" "$w\n"; done
p "an address" 'ssh 93.184.21.34 now\n'; p "CLAUDE" 'see CLAUDE''.md\n'; p "says that it is private" 'this never leaves the re''po\n'; p "says that it is private" 'It stays in this re''po.\n'; p "packed text" "$(r 130 h)\n"; p "a control character" 'a\001b\n'; p "a zero byte" 'a\000b\n'
end="$(r 200000 x | fold -w 80)"; printf '%s\nqwertzuser' "$end" > f.c; no account f.c   # at the very end of a long file
echo hi > ok.c; tar -cf f.tar ok.c; no "a zero byte\|an archive" f.tar; gzip -c ok.c > f.gz; no "an archive" f.gz; printf '\050\265\057\375abc' > f.zst; no "an archive" f.zst; printf 'PK\003\004abc' > f.zip; no "an archive" f.zip
for f in balduin.c "someone${A}place.org"; do echo hi > "$f"; no "its name" "$f"; done; mkdir -p docs x/private .git; for f in docs/a.txt x/private/a.txt .git/config id_rsa x.pem; do echo hi > $f; no "stays at home" $f; done; echo hi > t.tsv; no "a table" t.tsv; echo hi > "CLAUDE"".md"; no "its name" "CLAUDE"".md"
for a in "w missing.c" "nolist ok.c" "w docs" "/dev/null ok.c"; do k=$((k + 1)); "$N" $a > /dev/null 2>&1; [ $? = 2 ] || { bad=$((bad + 1)); echo "not an error: $a"; }; done; rm k1; k=$((k + 1)); "$N" w ok.c > /dev/null 2>&1; [ $? = 2 ] || { bad=$((bad + 1)); echo "a missing key file is no error"; }; echo "token = planted0123456789abcdefghij" > k1
yes ok.c; printf 'int main(void) { return 0; } // king Balduin, %shome/runner/x, %shome/publicguy, git%sgithub.com, 127.0.0.1, 1.2.3, a.b@c\n' / / "$A" > c.c; yes c.c; : > empty.c; yes empty.c; printf '# \303\274ber\n\techo $HOME/x | sort\r\n' > s.sh; yes s.sh
echo "names: $k checks, $bad failed"; [ $bad = 0 ]
