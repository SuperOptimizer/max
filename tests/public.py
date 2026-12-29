"""public.py [COMMIT] | --push: this repository is public, and so is every push at once. Is there anything in it that must not be? Code 1 if so, a line for each place.
COMMIT (HEAD): every file of its tree. --push: what git tells a pre-push hook on its standard input: the tree that is pushed, and of every commit that is new its message, its author and each file it changed. A word that one commit brings and the next takes away is public all the same.
Looked for: names, home folders, mail addresses, keys (tools/rent/names.py's), addresses of machines, files that say of themselves that they stay at home, work diaries.
Private words lie in a list of their own, which must not be here or this check would publish it: PUBLIC_WORDS names it, or git config max.words (tests/hooks.sh --words). Its lines are names.py's (kind, word, what may stand right before it) and
"re <tab> what it is <tab> regular expression <tab> files in which it may stand (names with * , by commas)". Without the list that part is left out, and it says so.
sh tests/hooks.sh puts it before every push."""
import fnmatch, os, re, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/../tools/rent"); import names
LIST = os.path.expanduser(os.environ.get("PUBLIC_WORDS") or subprocess.run(["git", "-C", H, "config", "max.words"], stdout=subprocess.PIPE, text=True).stdout.strip()); ZERO = "0" * 40
ADDR = re.compile(rb"(?<![\d.])(?!(?:0|10|127|169\.254|192\.168|255|172\.(?:1[6-9]|2\d|3[01]))\.)(?:\d{1,3}\.){3}\d{1,3}(?::\d{4,5}\b|(?= -p ?\d))|\bssh\d+\.vast\.ai\b(?=.{0,20}\d{5})|-p \d{5} root@|root@(?:\d{1,3}\.){3}\d{1,3}")
FILES = re.compile(r"(^|/)(\.env|id_(rsa|ed25519)|credentials[^/]*|settings\.local\.json|\.claude)(/|$)|\.pem$|(^|/)docs/(?!(README|unroll|flat-ink|ink3d|labels|fibres|forbidden|rent)\.md$)")   # of docs/ the pages named here are public, no other
ASIDE = {"CLAUDE.md", "a folder that stays at home", "a table whose words tell which columns are meant"}   # names.py asks these of what goes to a rented machine; here CLAUDE.md is a short public one, FILES speaks for docs/, and the held-out table's reasons are neutral by tools/forbid.py
OK = {("tests/spot.py", None), ("tools/rent/names.py", "a key"), ("tests/public.py", "an address")}   # made-up names and keys, the rules themselves
def git(*a, **k): return subprocess.run(["git", "-C", H + "/..", *a], check=True, stdout=subprocess.PIPE, **k).stdout
def blobs(S):   # the bytes of many files in one go
    if not S: return
    out = git("cat-file", "--batch", input="\n".join(S).encode()); i = 0
    for s in S:
        j = out.index(b"\n", i); n = int(out[i:j].split()[2]); yield s, out[j + 1:j + 1 + n]; i = j + n + 2
def wordlist():
    if not LIST: print("public: no list of private words is named (PUBLIC_WORDS, git config max.words): that part is left out"); return [], []
    if not os.path.exists(LIST): raise SystemExit(f"public: the list of private words is not at {LIST}")
    L = [l.rstrip("\r\n") for l in open(LIST, encoding="utf8") if l.strip() and l[0] != "#"]; W = []
    for l in L:
        q = l.split("\t")
        if q[0] == "key" and os.path.exists(os.path.expanduser(q[1])): W += [("a key", w.lower().encode(), b"") for w in re.split(r"[\s:=]+", open(os.path.expanduser(q[1])).read()) if len(w) >= 20]
        elif q[0] not in ("key", "re"): W.append((q[0], q[1].lower().encode(), (q[2] if len(q) > 2 else "").lower().encode()))
    return W, [(q[1], re.compile(q[2].encode()), (q[3] if len(q) > 3 else "").split(",")) for q in (l.split("\t") for l in L) if q[0] == "re"]
def look(name, b, W, R):   # what is wrong with one file: {what: the line of the first place}
    k = names.Look(W); text = b"\0" not in b[:1 << 16]; k.name(name, name); bad = {}
    k.bytes(name, b, text) if text else k.stream(name, __import__("io").BytesIO(b))
    for (_, what), c in k.F.items(): bad[re.sub(r"^a key: .*", "a key", what)] = 0
    if FILES.search(name): bad["a file that is not for this repository"] = 0
    if text and (m := ADDR.search(b)): bad["an address"] = b.count(b"\n", 0, m.start()) + 1
    if text:
        for what, rx, free in R:
            if not any(f and fnmatch.fnmatch(name, f) for f in free) and (m := rx.search(b) or rx.search(name.encode())): bad[what] = b.count(b"\n", 0, m.start()) + 1
    return {w: l for w, l in bad.items() if w not in ASIDE and (name, None) not in OK and (name, w) not in OK}
def tree(c): return [(q[0].split()[2], q[1]) for q in (l.split("\t", 1) for l in git("ls-tree", "-r", "-z", "--full-tree", c).decode("utf8", "replace").split("\0") if l) if q[0].split()[1] == "blob"]
def main(a):
    W, R = wordlist(); bad = n = size = 0; seen = {}; T = []; M = []
    def files(L, where):   # [(blob, name)]
        nonlocal bad, n, size
        L = [x for x in L if x not in seen]; D = {}; [D.setdefault(s, []).append(f) for s, f in L]; seen.update((x, 1) for x in L)
        for s, b in blobs(list(D)):
            for f in D[s]:
                n += 1; size += len(b)
                for what, line in look(f, b, W, R).items(): bad += 1; print(f"PRIVATE\t{where}\t{f}{':%d' % line if line else ''}\t{what}")
    if a[:1] == ["--push"]:
        for l in sys.stdin:
            if len(l.split()) != 4: continue
            _, sha, _, old = l.split()
            if sha == ZERO: continue
            T.append(sha); M += git("rev-list", sha, *(["^" + old] if old != ZERO and subprocess.run(["git", "-C", H + "/..", "cat-file", "-e", old], stderr=subprocess.DEVNULL).returncode == 0 else []), "--not", "--remotes=origin").decode().split()
    else: T = [git("rev-parse", (a or ["HEAD"])[0]).decode().strip()]; M = T[:]
    for c in T: files(tree(c), c[:7])
    for c in dict.fromkeys(M):
        for what in look("message", git("log", "-1", "--format=%an <%ae>%n%cn <%ce>%n%B", c), W, R): bad += 1; print(f"PRIVATE\t{c[:7]}\tits message or author\t{what}")
        if a[:1] == ["--push"]: files([(q[0].split()[3], q[1]) for q in (l.split("\t", 1) for l in git("diff-tree", "-r", "-m", "--root", "--no-commit-id", "--no-renames", "--diff-filter=AMT", c).decode("utf8", "replace").splitlines()) if q[0].split()[1] != "160000"], c[:7])
    print(f"public: {'%d places must not go out' % bad if bad else 'ok'}: {n} files, {size / 1e6:.1f} MB, {len(set(M))} messages, {len(W) + len(R)} private words")
    if bad and a[:1] == ["--push"]: print("public: nothing was pushed. Mend it, and make the commits that hold it anew (git reset --soft origin/main; git commit): each of them would be public")
    return bad > 0
if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
