// names WORDS FILE..: may these files go to a rented machine? Small plain texts only (sources, scripts): what names.py looks for in packages, for the files that are sent one by one; where the two differ, this one is the stricter.
//   One line a file, CLEAN or REFUSED with the rule, how many places and the first one's line; the words themselves are never printed. Code 0: all clean; 1: something refused; 2: not looked at to the end (then nothing may go).
//   WORDS (outside the repository): "kind <tab> word <tab> what may stand right before it"; "free <tab> word": allowed as a home or an address; "key <tab> ~/file": the long words of that file.
// Refused without a look inside: archives, a zero byte or other control characters, packed text (120 letters without a break), tables (.tsv, .csv: their words may tell of a place on a papyrus), over 64 MB.
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { char *kind, *word, *before; size_t n, nb; } Word;
typedef struct { const char *what; int n; long line; } Hit;
static Word *W; static int nw, nh; static Hit H[64];
static const char *now = "", *text;   // the file that is looked at, and its bytes as they are
static _Noreturn void fail(const char *a, const char *b) { fflush(stdout); fprintf(stderr, "names: %s %s: not looked at to the end, nothing may go\n", a, b); exit(2); }
static void *mem(void *o, size_t n) { void *p = realloc(o, n ? n : 1); if (!p) fail("no memory for", now); return p; }
static char *slurp(const char *f, size_t *n) {   // a whole file, to its last byte
    FILE *h = fopen(f, "rb"); if (!h) fail("cannot open", "a file");
    char *b = NULL; size_t m = 0, r; *n = 0;
    do { if (*n + 65536 > m) b = mem(b, (m = 2 * m + 65537) + 1); r = fread(b + *n, 1, 65536, h); *n += r; } while (r == 65536 && *n <= 64u << 20);
    if (ferror(h) || fseek(h, 0, SEEK_END)) fail("cannot read", "a file");
    long s = ftell(h); if (s < 0 || (*n <= 64u << 20 && (size_t)s != *n)) fail("cannot read", "a file to its end");
    fclose(h); b[*n] = 0; return b;
}
static int wc(int c) { return isalnum((unsigned char)c) || c == '_'; }   // \w
static int nc(int c) { return wc(c) || c == '.' || c == '-'; }          // of a name
static void say(const char *what, const char *at) {
    long l = 1; if (text && at) for (const char *p = text; p < at; p++) l += *p == '\n';
    for (int i = 0; i < nh; i++) if (!strcmp(H[i].what, what)) { H[i].n++; return; }
    if (nh < 64) H[nh++] = (Hit){what, 1, at ? l : 0};
}
static void lower(char *s) { for (; *s; s++) *s = (char)tolower((unsigned char)*s); }
static char *dup(const char *s, size_t n) { char *p = mem(NULL, n + 1); memcpy(p, s, n); p[n] = 0; return p; }
static void add(const char *kind, const char *w, size_t n, const char *b) { W = mem(W, (size_t)(nw + 1) * sizeof *W); Word *q = &W[nw++]; *q = (Word){dup(kind, strlen(kind)), dup(w, n), dup(b, strlen(b)), n, strlen(b)}; lower(q->word); lower(q->before); }
static void words(const char *f) {
    size_t n; char *b = slurp(f, &n); int real = 0;
    for (char *l = b, *e; *l; l = e) {
        e = l + strcspn(l, "\n"); if (*e) *e++ = 0; l[strcspn(l, "\r")] = 0; char *w = strchr(l, '\t'), *x; if (!w || l[0] == '#') continue; *w++ = 0; x = strchr(w, '\t'); if (x) *x++ = 0; if (!*w) continue;
        if (strcmp(l, "key")) { add(l, w, strlen(w), x ? x : ""); real += strcmp(l, "free") != 0; continue; }
        char p[4096]; const char *home = getenv("HOME"); if (!home || !*home) home = getenv("USERPROFILE"); if (*w == '~' && !home) fail("no home folder for", "a key file");
        snprintf(p, sizeof p, "%s%s", *w == '~' ? home : "", *w == '~' ? w + 1 : w); size_t m; char *k = slurp(p, &m); int any = 0;
        for (char *s = k; s < k + m;) { size_t c = strcspn(s, " \t\r\n\v\f:="); if (c >= 20) add("a key of ours", s, c, ""), any = 1; s += c + 1; }
        memset(k, 0, m); free(k); if (!any) fail("no long word in", "a key file"); real++;
    }
    free(b); if (!real) fail("no words in", "the list");
}
static int freed(const char *s, size_t n) { static const char *F[] = {"runner", "runneradmin", "conda", "vsts", "builder", "user", "myuser", "u", "root"}; size_t k = 0;
    while (k < n && s[k] == 'x') k++; if (k == n) return 1;
    for (size_t i = 0; i < sizeof F / sizeof *F; i++) if (strlen(F[i]) == n && !memcmp(F[i], s, n)) return 1;
    for (int i = 0; i < nw; i++) if (!strcmp(W[i].kind, "free") && W[i].n == n && !memcmp(W[i].word, s, n)) return 1;
    return 0; }
static size_t run(const char *s, int (*of)(int)) { size_t n = 0; while (s[n] && of(s[n])) n++; return n; }
static int dash(int c) { return wc(c) || c == '-'; } static int hex(int c) { return isxdigit((unsigned char)c); } static int dom(int c) { return isalnum((unsigned char)c) || c == '-' || c == '.'; } static int b64(int c) { return isalnum((unsigned char)c) || c == '+' || c == '/'; }
static int loc(int c) { return wc(c) || strchr(".%+-", c) != NULL; } static int an(int c) { return isalnum((unsigned char)c); }
static void look(const char *b, const char *l, size_t n, const char *ofname) {   // b: as it is, l: in small letters; ofname: NULL, or what to say when this is a file's name
#define SAY(w, p) say(ofname ? ofname : (w), ofname ? NULL : b + ((p) - l))
    for (int i = 0; i < nw; i++) if (strcmp(W[i].kind, "free")) for (const char *p = l; (p = strstr(p, W[i].word)); p++) if (!W[i].nb || p < l + W[i].nb || memcmp(p - W[i].nb, W[i].before, W[i].nb)) SAY(W[i].kind, p);
    static const char *dir[] = {"home", "users"};
    for (int i = 0; i < 2; i++) for (const char *p = l; (p = strstr(p, dir[i])); p++) { const char *q = p + strlen(dir[i]); if (p == l || !strchr("/\\", p[-1]) || !*q || !strchr("/\\", *q)) continue; q += strspn(q, "/\\"); size_t k = run(q, nc); if (k && an(*q) && !freed(q, k)) SAY("a home folder", p); }
    for (const char *p = l; (p = strchr(p, '@')); p++) {
        const char *a = p; while (a > l && loc(a[-1])) a--; while (a < p && !an(*a)) a++; if (a == p) continue; size_t d = run(p + 1, dom); static const char *T[] = {"com", "org", "net", "edu", "gov", "io", "dev", "me", "ai", "de", "uk"}; size_t end = 0;
        for (size_t k = 1; k < d; k++) if (p[1 + k] == '.') for (size_t t = 0; t < sizeof T / sizeof *T; t++) { size_t m = strlen(T[t]); if (!memcmp(p + 2 + k, T[t], strnlen(p + 2 + k, m) < m ? 1 : m) && strnlen(p + 2 + k, m) == m && !wc(p[2 + k + m])) end = 2 + k + m; }
        if (!end) continue; char *m = dup(a, (size_t)(p - a) + end); size_t sh = !strncmp(p + 1, "ssh", 3) ? 4 + strspn(p + 4, "0123456789") : 0; int ok = strstr(m, "noreply") || strstr(m, "no-reply") || !strncmp(m, "git@github", 10) || !strncmp(p, "@example.", 9) || (sh && !strncmp(p + sh, ".vast.ai", 8));
        for (int i = 0; i < nw; i++) ok |= !strcmp(W[i].kind, "free") && !strcmp(W[i].word, m); if (!ok) SAY("a mail address", p); free(m);
    }
    static const struct { const char *s; int least; int (*of)(int); } K[] = {{"hf" "_", 30, an}, {"ghp" "_", 36, an}, {"gho" "_", 36, an}, {"ghu" "_", 36, an}, {"ghs" "_", 36, an}, {"ghr" "_", 36, an}, {"github_" "pat_", 20, wc}, {"rpa" "_", 30, an}, {"sk-" "ant-", 20, dash}, {"ak" "ia", 16, an}, {"x-amz-" "signature=", 20, hex}, {"ssh-rsa" " aaaa", 20, b64}, {"ssh-ed25519" " aaaa", 20, b64}, {"private" " key-----", 0, an}};
    for (size_t i = 0; i < sizeof K / sizeof *K; i++) for (const char *p = l; (p = strstr(p, K[i].s)); p++) if (run(p + strlen(K[i].s), K[i].of) >= (size_t)K[i].least) SAY("a key", p);
    for (const char *p = l; p < l + n; p++) {
        if (isdigit((unsigned char)*p) && (p == l || (!isdigit((unsigned char)p[-1]) && p[-1] != '.'))) { int v[4], k = 0; const char *q = p; while (k < 4 && isdigit((unsigned char)*q)) { v[k] = 0; int c = 0; while (isdigit((unsigned char)*q) && c++ < 4) v[k] = v[k] * 10 + *q++ - '0'; k++; if (k < 4) { if (*q != '.') break; q++; } }
            if (k == 4 && v[0] < 256 && v[1] < 256 && v[2] < 256 && v[3] < 256 && v[0] != 0 && v[0] != 10 && v[0] != 127 && v[0] != 255 && !isdigit((unsigned char)*q)) SAY("an address", p); }
        if (b64(*p) && (p == l || !b64(p[-1]))) { size_t k = run(p, b64); if (k >= 120) SAY("packed text", p); p += k ? k - 1 : 0; }
    }
    for (const char *p = l; (p = strstr(p, "claude" ".md")); p++) SAY("CLAUDE" ".md", p);
    for (const char *p = l; (p = strstr(p, "re" "po")); p++) if (!wc(p[4])) for (int i = 0; i < 2; i++) { const char *t = i ? "the " : "this ", *V[] = {"leave ", "leaves ", "stay in ", "stays in ", "remain in ", "remains in "}; size_t m = strlen(t); if (p - l < (long)m || memcmp(p - m, t, m)) continue;
            for (int j = 0; j < 6; j++) { size_t g = strlen(V[j]); if (p - l >= (long)(m + g) && !memcmp(p - m - g, V[j], g)) SAY("it says that it is private", p); } }
#undef SAY
}
static void name(const char *f) {
    char *p = dup(f, strlen(f)); lower(p); for (char *q = p; *q; q++) if (*q == '\\') *q = '/'; char *b = strrchr(p, '/'); b = b ? b + 1 : p; size_t n = strlen(b); text = NULL; look(b, b, n, "its name");
    char *s = mem(NULL, strlen(p) + 3); sprintf(s, "/%s/", p); static const char *D[] = {"/docs/", "/private/", "/.git/", "/.claude/", "/__pycache__/", "/.env/", "/id_rsa/", "/id_ed25519/", "/settings.local.json/", "/credentials"};
    for (size_t i = 0; i < sizeof D / sizeof *D; i++) if (strstr(s, D[i])) say("a folder or file that stays at home", NULL);
    if (n > 4 && !strcmp(b + n - 4, ".pem")) say("a folder or file that stays at home", NULL); if (n > 4 && (!strcmp(b + n - 4, ".tsv") || !strcmp(b + n - 4, ".csv"))) say("a table", NULL);
    free(s); free(p);
}
int main(int c, char **v) {
    if (c < 3) { fprintf(stderr, "names WORDS FILE..\n"); return 2; }
    words(v[1]); int bad = 0;
    for (int i = 2; i < c; i++) {
        now = v[i]; nh = 0; name(v[i]); int badname = 0; for (int k = 0; k < nh; k++) badname |= !strcmp(H[k].what, "its name"); size_t n; char *b = slurp(v[i], &n); text = b; static const struct { const char *s; size_t n, at; } Z[] = {{"\x28\xb5\x2f\xfd", 4, 0}, {"\x1f\x8b", 2, 0}, {"PK\3\4", 4, 0}, {"ustar", 5, 257}, {"BZh", 3, 0}, {"\xfd" "7zXZ", 5, 0}, {"7z\xbc\xaf", 4, 0}, {"\x93NUMPY", 6, 0}, {"Rar!", 4, 0}};
        int shut = 0; for (size_t k = 0; k < sizeof Z / sizeof *Z; k++) if (n >= Z[k].at + Z[k].n && !memcmp(b + Z[k].at, Z[k].s, Z[k].n)) say("an archive or array", NULL), shut = 1;
        if (n > 64u << 20) say("too big", NULL), shut = 1;
        for (size_t k = 0; k < n; k++) if ((unsigned char)b[k] < 32 && !strchr("\t\r\n", b[k] ? b[k] : 1)) { say(b[k] ? "a control character" : "a zero byte", b + k); shut |= !b[k]; break; }
        if (!shut) { char *l = dup(b, n); lower(l); look(b, l, n, NULL); free(l); }
        char who[32]; snprintf(who, sizeof who, "file %d", i - 1); const char *f = badname ? who : v[i];
        for (int k = 0; k < nh; k++) printf("REFUSED\t%s\t%s\t%d places, first in line %ld\n", f, H[k].what, H[k].n, H[k].line);
        printf("%s\t%s\t%zu bytes looked at\n", nh ? "REFUSED" : "CLEAN", f, n); bad |= nh > 0; free(b);
    }
    if (fflush(stdout) || ferror(stdout)) fail("cannot write", "the answer"); return bad;
}
