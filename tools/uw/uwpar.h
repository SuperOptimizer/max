/* uwpar.h: a parallel for over [0, n) on UW_THREADS (default 16) pthreads, items handed out one at a time */
#pragma once
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
typedef struct { void (*fn)(int64_t, void *); void *arg; int64_t n; _Atomic int64_t next; } uwpar_job;
static void *uwpar_main(void *p)
{
    uwpar_job *j = p;
    for (int64_t i; (i = atomic_fetch_add(&j->next, 1)) < j->n;) j->fn(i, j->arg);
    return nullptr;
}
static inline int uw_threads(void) { const char *e = getenv("UW_THREADS"); const int nt = e && atoi(e) > 0 ? atoi(e) : 16; return nt > 64 ? 64 : nt; }
static inline void uw_par_on(int nt, int64_t n, void (*fn)(int64_t, void *), void *arg)
{
    uwpar_job j = {fn, arg, n, 0};
    pthread_t th[64];
    if (nt > 64) nt = 64;
    for (int t = 0; t < nt; t++) pthread_create(&th[t], nullptr, uwpar_main, &j);
    for (int t = 0; t < nt; t++) pthread_join(th[t], nullptr);
}
static inline void uw_par_for(int64_t n, void (*fn)(int64_t, void *), void *arg) { uw_par_on(uw_threads(), n, fn, arg); }
