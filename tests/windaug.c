/* src/windaug.h: the bend moves the scan and the turns asked for alike; places outside the scan stay outside; blurring and sharpening keep an even grey; noise has the spread asked for; nothing is asked in a hole */
#include "../src/windaug.h"
#include <stdio.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static double turn(double z, double y, double x) { return (.35 * z + .2 * y + x) / 26 + .8 * sin(x / 90) * cos(z / 70); }
static int bad;
static void is(int ok, const char *what, double v) { printf("%s %s: %g\n", ok ? "ok  " : "BAD ", what, v); bad += !ok; }
int main(int argc, char **argv)
{
    const int64_t P = argc > 1 ? atoll(argv[1]) : 256, Q = P / 4; const size_t V = (size_t)(P * P * P), C = (size_t)(Q * Q * Q);
    uint8_t *ct = wa_m(V + 64), *w = wa_m(C), *t = wa_m(V + 64); float *f = wa_m(4 * C); wa_room m = {0}; uint64_t s = 7;
    #define FRESH() do { for (int64_t z = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++) ct[(z * P + y) * P + x] = x + y < P / 8 ? 0 : (uint8_t)lrint(128 + 100 * cos(2 * M_PI * turn((double)z, (double)y, (double)x))); \
        for (int64_t z = 0; z < Q; z++) for (int64_t y = 0; y < Q; y++) for (int64_t x = 0; x < Q; x++) f[(z * Q + y) * Q + x] = (float)turn(4. * (double)z + 1.5, 4. * (double)y + 1.5, 4. * (double)x + 1.5), w[(z * Q + y) * Q + x] = 4 * (x + y) < P / 8 + 8 ? 0 : 100; } while (0)
    for (int k = 0; k < 4; k++) {
        FRESH(); memcpy(t, ct, V); double e = 0, e0 = 0, far = 0, n = 0; double T = now(); wa_augment(ct, f, w, 1, P, (wa_how){1, 0, 0}, &m, &s); T = now() - T;
        for (int64_t z = 0; z < Q; z++) for (int64_t y = 0; y < Q; y++) for (int64_t x = 0; x < Q; x++) if (w[(z * Q + y) * Q + x]) {
            double v = 0; for (int c = 0; c < 8; c++) v += .125 * ct[((4 * z + 1 + (c >> 2)) * P + 4 * y + 1 + (c >> 1 & 1)) * P + 4 * x + 1 + (c & 1)];
            const double was = turn(4. * (double)z + 1.5, 4. * (double)y + 1.5, 4. * (double)x + 1.5), F = f[(z * Q + y) * Q + x]; e += fabs(v - 128 - 100 * cos(2 * M_PI * F)), e0 += fabs(v - 128 - 100 * cos(2 * M_PI * was)), far = fmax(far, fabs(F - was)), n++;
        }
        is(e / n < 4, "the scan shows the turn that is asked, greys apart (of 200)", e / n); printf("     without moving the labels %.1f; the furthest move %.2f turns; %.2f s\n", e0 / n, far, T);
        int64_t d = 0; for (int64_t a = 0; a < P; a++) for (int64_t b = 0; b < P; b++) d += ct[a * P + b] != t[a * P + b], d += ct[(a * P + b) * P] != t[(a * P + b) * P], d += ct[(a * P + P - 1) * P + b] != t[(a * P + P - 1) * P + b];
        is(d == 0, "voxels changed on three faces", (double)d);
    }
    for (int a = -30; a <= 64; a += 47) {
        for (size_t i = 0; i < V; i++) ct[i] = i % 97 ? 90 : 0;
        double T = now(); wa_sharp(ct, P, a); T = now() - T; int64_t d = 0; for (size_t i = 0; i < V; i++) d += ct[i] != (i % 97 ? 90 : 0); is(d == 0, "an even grey changed by the three taps, voxels", (double)d); printf("     %.2f s\n", T);
    }
    FRESH(); memcpy(t, ct, V); wa_sharp(ct, P, 64); { double a = 0, b = 0; for (int64_t x = P / 2; x < P - 1; x++) { const size_t i = (size_t)((P / 2 * P + P / 2) * P + x); a += abs(t[i + 1] - t[i]), b += abs(ct[i + 1] - ct[i]); } is(b < a, "steps along a row, blurred over as they were", b / a); }
    FRESH(); memcpy(t, ct, V); wa_sharp(ct, P, -30); { double a = 0, b = 0; for (int64_t x = P / 2; x < P - 1; x++) { const size_t i = (size_t)((P / 2 * P + P / 2) * P + x); a += abs(t[i + 1] - t[i]), b += abs(ct[i + 1] - ct[i]); } is(b > a, "steps along a row, sharpened over as they were", b / a); }
    for (size_t i = 0; i < V; i++) ct[i] = i % 97 ? 128 : 0;
    { double T = now(); wa_noise(ct, P, 9, &s); T = now() - T; double q = 0, a = 0, n = 0; int64_t z = 0; for (size_t i = 0; i < V; i++) if (i % 97) q += (ct[i] - 128.) * (ct[i] - 128.), a += ct[i] - 128., n++; else z += ct[i] != 0; is(fabs(sqrt(q / n) - 9) < .2, "noise of 9 has a spread of", sqrt(q / n)); is(fabs(a / n) < .1, "and a mean of", a / n), is(z == 0, "voxels outside the scan that it lit", (double)z); printf("     %.2f s\n", T); }
    FRESH(); memcpy(t, ct, V); { const int64_t in = wa_augment(ct, f, w, 1, P, (wa_how){0, 1, 0}, &m, &s); int64_t d = 0, c = 0, n = 0; for (int64_t z = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++) { const size_t i = (size_t)((z * P + y) * P + x), q = (size_t)((z / 4 * Q + y / 4) * Q + x / 4); if (ct[i] != t[i]) c++, d += w[q] > 0; } for (size_t i = 0; i < C; i++) n += w[i] > 0; is(c > 0 && d == 0, "changed voxels in cells that are still asked", (double)d), is(in == n, "cells counted as asked, less those that are", (double)(in - n)); }
    FRESH(); { double T = now(); const int64_t in = wa_augment(ct, f, w, 1, P, (wa_how){1, 1, 1}, &m, &s); is(in > 0, "everything at once, cells asked", (double)in); printf("     %.2f s\n", now() - T); }
    return printf(bad ? "%d BAD\n" : "windaug: ok\n", bad), bad > 0;
}
