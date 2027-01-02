/* gradcmp REF OTHER...: folders of `wind96 grad`, each against the first: place by place the loss, the gradients' cosine and lengths, and the parameters that differ most.
   A faster or coarser way to compute the same step passes at a cosine of .999 or more at every place (nwc's docs/internals.md, "Low precision in training: what holds"); code 1 if one does not.
   mcc -O2 -o out/gradcmp tools/gradcmp.c -lm */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PAR = 4096, PLACES = 256 };
typedef struct { int n, np, id[PAR], at[PLACES]; long len[PAR]; double loss[PLACES]; } run;
typedef struct { double c, s; int id; long n; } part;

static void die(const char *what, const char *of) { fprintf(stderr, "gradcmp: %s: %s\n", of, what); exit(2); }
static void head(const char *d, run *r)   /* grad.tsv: a line of parameters "id:elements:..", then a line "place loss" each */
{
    char p[2048], *l = nullptr;
    size_t cap = 0;
    snprintf(p, sizeof p, "%s/grad.tsv", d);
    FILE *f = fopen(p, "r");
    if (!f || getline(&l, &cap, f) < 0) die("cannot be read", p);
    strtok(l, "\t\r\n");
    for (char *s; (s = strtok(nullptr, "\t\r\n"));) {
        if (r->n == PAR || sscanf(s, "%d:%ld", &r->id[r->n], &r->len[r->n]) != 2 || r->len[r->n] < 0) die("a parameter that is none, or too many", p);
        r->n++;
    }
    while (getline(&l, &cap, f) > 0) {
        if (r->np == PLACES || sscanf(l, "%d %lf", &r->at[r->np], &r->loss[r->np]) != 2) die("a place that is none, or too many", p);
        r->np++;
    }
    free(l), fclose(f);
    if (!r->n || !r->np) die("holds nothing", p);
}
static float *grad(const char *d, int k, size_t n)
{
    char p[2048];
    snprintf(p, sizeof p, "%s/grad-%d.f32", d, k);
    FILE *f = fopen(p, "rb");
    float *x = malloc(4 * n + 4);
    if (!f || !x || fread(x, 4, n + 1, f) != n) die("not the gradient's size", p);   /* (one more is asked for: a longer file is wrong too) */
    fclose(f);
    return x;
}
static int by_cos(const void *a, const void *b) { const double x = ((const part *)a)->c, y = ((const part *)b)->c; return (x > y) - (x < y); }

int main(int c, char **v)
{
    static run r, o;
    static part b[PAR];
    int bad = 0;
    if (c < 3) return fputs("gradcmp REF OTHER...\n", stderr), 2;
    head(v[1], &r);
    size_t all = 0;
    for (int i = 0; i < r.n; i++) all += (size_t)r.len[i];
    for (int a = 2; a < c; a++) {
        memset(&o, 0, sizeof o), head(v[a], &o);
        if (o.n != r.n || o.np != r.np || memcmp(o.id, r.id, sizeof r.id) || memcmp(o.len, r.len, sizeof r.len) || memcmp(o.at, r.at, sizeof r.at)) die("not the same net or places", v[a]);
        double low = 1;
        for (int k = 0; k < r.np; k++) {
            float *g = grad(v[1], r.at[k], all), *h = grad(v[a], r.at[k], all);
            double gg = 0, hh = 0, gh = 0, off = 0;
            size_t at = 0;
            int m = 0;
            for (int i = 0; i < r.n; i++) {
                double uu = 0, vv = 0, uv = 0;
                for (const size_t e = at + (size_t)r.len[i]; at < e; at++) uu += (double)g[at] * g[at], vv += (double)h[at] * h[at], uv += (double)g[at] * h[at];
                gg += uu, hh += vv, gh += uv;
                if (uu > 0) { b[m] = (part){uv / sqrt(uu * vv + 1e-300), uu, r.id[i], r.len[i]}; if (b[m].c < .99) off += uu; m++; }
            }
            const double q = gh / sqrt(gg * hh);
            if (!(q >= low)) low = q;   /* (not a number counts as worst) */
            qsort(b, (size_t)m, sizeof *b, by_cos);
            printf("%s place %d: loss %.6f %.6f, cosine %.7f, length %.6f; tensors under .99 hold %.3f %% of the square; worst", v[a], r.at[k], r.loss[k], o.loss[k], q, sqrt(hh / gg), 100 * off / gg);
            for (int i = 0; i < m && i < 4; i++) printf("%s %d (%ld) %.5f of %.4f %%", i ? ";" : "", b[i].id, b[i].n, b[i].c, 100 * b[i].s / gg);
            puts(""), free(g), free(h);
        }
        printf("%s: smallest cosine %.7f %s\n", v[a], low, low >= .999 ? "ok" : "FAILED"), bad |= !(low >= .999);
    }
    return bad;
}
