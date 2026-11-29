/* Correctness fuzz + latency/memory benchmark for ds4_tokidx.
 *   test_tokidx          fuzz against a brute-force oracle, rewind equivalence
 *   test_tokidx bench    memory and lookup latency at 8K..1M tokens */
#include "../ds4_tokidx.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* tokens with small alphabets, copied spans and mutations: many repeated n-grams */
static void gen(uint32_t *t, uint32_t n, uint32_t alpha) {
    uint32_t i = 0;
    while (i < n) {
        if (i > 64 && rnd() % 3 == 0) {
            uint32_t src = rnd() % (i - 8), l = 4 + rnd() % 40;
            for (uint32_t k = 0; k < l && i < n; k++) t[i++] = (rnd() % 50 == 0) ? rnd() % alpha : t[src + k];
        } else {
            t[i++] = rnd() % alpha;
        }
    }
}

static uint32_t brute(const uint32_t *t, uint32_t len, int *out, uint32_t kmax, uint32_t min_run, uint32_t *run_out) {
    uint32_t best = 0, bq = 0;
    if (!kmax || len < 8) return 0;
    for (uint32_t q = len - 2u;; q--) {
        uint32_t run = 0;
        while (run < DS4_TOKIDX_RUN_CAP && run <= q && t[q - run] == t[len - 1u - run]) run++;
        if (run >= DS4_TOKIDX_GRAM && run > best) { best = run; bq = q; }
        if (q == 0) break;
    }
    *run_out = best;
    if (best < min_run || !best) return 0;
    uint32_t avail = len - 1u - bq, c = avail < kmax ? avail : kmax;
    for (uint32_t i = 0; i < c; i++) out[i] = (int)t[bq + 1u + i];
    return c;
}

static int check_equal(const ds4_tokidx *a, const ds4_tokidx *b, const char *what) {
    if (a->len != b->len || memcmp(a->tok, b->tok, a->len * 4)) { printf("FAIL %s: tokens differ\n", what); return 1; }
    int ao[16], bo[16];
    for (uint32_t mr = 4; mr <= 24; mr += 20) {
        uint32_t ca = ds4_tokidx_propose(a, ao, 16, mr, 1u << 30, NULL);
        uint32_t cb = ds4_tokidx_propose(b, bo, 16, mr, 1u << 30, NULL);
        if (ca != cb || memcmp(ao, bo, ca * sizeof(int))) { printf("FAIL %s: proposals differ\n", what); return 1; }
    }
    return 0;
}

static int fuzz(void) {
    int fails = 0;
    long checked = 0;
    for (int round = 0; round < 300 && !fails; round++) {
        uint32_t alpha = round % 3 == 0 ? 3 : round % 3 == 1 ? 12 : 200;
        uint32_t n = 40 + rnd() % 1500;
        uint32_t *t = malloc(n * 4);
        gen(t, n, alpha);
        ds4_tokidx ix; ds4_tokidx_init(&ix, 4096);
        for (uint32_t i = 0; i < n && !fails; i++) {
            ds4_tokidx_append(&ix, t[i]);
            if (i % 7 == 0 || i == n - 1) {
                for (uint32_t mr = 4; mr <= 24; mr += 20) {
                    int a[8], b[8]; uint32_t br;
                    uint32_t ca = ds4_tokidx_propose(&ix, a, 8, mr, 1u << 30, NULL);
                    uint32_t cb = brute(t, i + 1, b, 8, mr, &br);
                    if (ca != cb || memcmp(a, b, ca * sizeof(int))) {
                        printf("FAIL oracle: round %d len %u min_run %u got %u want %u\n", round, i + 1, mr, ca, cb);
                        fails++; break;
                    }
                    checked++;
                }
            }
        }
        /* rewind equivalence: truncate to random points, rebuild a clean index, compare;
         * then re-append different tokens (rejected suffix replaced) */
        for (int k = 0; k < 6 && !fails; k++) {
            uint32_t cut = rnd() % (ix.len + 1);
            ds4_tokidx_truncate(&ix, cut);
            ds4_tokidx clean; ds4_tokidx_init(&clean, 4096);
            for (uint32_t i = 0; i < cut; i++) ds4_tokidx_append(&clean, ix.tok[i]);
            fails += check_equal(&ix, &clean, "truncate");
            uint32_t extra = rnd() % 200;
            for (uint32_t i = 0; i < extra; i++) {
                uint32_t v = rnd() % alpha;
                ds4_tokidx_append(&ix, v); ds4_tokidx_append(&clean, v);
            }
            fails += check_equal(&ix, &clean, "truncate+append");
            /* sync against a fresh token array with a divergent tail */
            int *arr = malloc((ix.len + 10) * sizeof(int));
            for (uint32_t i = 0; i < ix.len; i++) arr[i] = (int)ix.tok[i];
            uint32_t pivot = ix.len ? rnd() % ix.len : 0;
            for (uint32_t i = pivot; i < ix.len; i++) arr[i] = (int)(rnd() % alpha);
            ds4_tokidx_sync(&ix, arr, ix.len);
            ds4_tokidx c2; ds4_tokidx_init(&c2, 4096);
            for (uint32_t i = 0; i < ix.len; i++) ds4_tokidx_append(&c2, (uint32_t)arr[i]);
            fails += check_equal(&ix, &c2, "sync");
            free(arr); ds4_tokidx_free(&clean); ds4_tokidx_free(&c2);
        }
        ds4_tokidx_free(&ix); free(t);
    }
    printf("fuzz: %ld oracle comparisons, %d failures\n", checked, fails);
    return fails;
}

static void bench(void) {
    const uint32_t sizes[] = {8192, 32768, 131072, 262144, 524288, 1048576};
    printf("%9s %10s %12s %12s %12s %10s\n", "tokens", "index MiB", "build ms", "lookup us avg", "lookup us p99", "hit rate");
    for (unsigned s = 0; s < sizeof(sizes) / sizeof(*sizes); s++) {
        uint32_t n = sizes[s];
        uint32_t *t = malloc(n * 4); gen(t, n, 4000);
        ds4_tokidx ix; ds4_tokidx_init(&ix, n + 16);
        double t0 = now();
        for (uint32_t i = 0; i < n; i++) ds4_tokidx_append(&ix, t[i]);
        double build = (now() - t0) * 1e3;
        /* lookups at the end of the context: truncate to random points inside the history,
         * as if generation had reached them, and propose */
        enum { Q = 2000 };
        double *lat = malloc(Q * sizeof(double)); int hits = 0;
        ds4_tokidx full = ix;
        for (int q = 0; q < Q; q++) {
            uint32_t at = n / 2 + rnd() % (n / 2);
            ix.len = at; /* read-only view of the prefix (propose does not touch head) */
            int out[8];
            double a = now();
            uint32_t c = ds4_tokidx_propose(&ix, out, 8, 8, 64, NULL);
            lat[q] = (now() - a) * 1e6; hits += c > 0;
        }
        ix = full;
        double sum = 0; for (int q = 0; q < Q; q++) sum += lat[q];
        for (int i = 0; i < Q; i++) for (int j = i + 1; j < Q; j++) if (lat[j] < lat[i]) { double x = lat[i]; lat[i] = lat[j]; lat[j] = x; }
        printf("%9u %10.2f %12.2f %12.2f %12.2f %9.1f%%\n", n, ds4_tokidx_bytes(&ix) / 1048576.0, build, sum / Q, lat[(int)(Q * 0.99)], 100.0 * hits / Q);
        ds4_tokidx_free(&ix); free(lat); free(t);
    }
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "bench")) { bench(); return 0; }
    int f = fuzz();
    printf(f ? "test_tokidx: FAIL\n" : "test_tokidx: OK\n");
    return f != 0;
}
