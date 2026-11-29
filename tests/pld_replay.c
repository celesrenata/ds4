/* Offline replay of prompt-lookup drafting over captured greedy output.
 * Compares the legacy 131K-token latest-occurrence scan with ds4_tokidx, for a
 * sweep of draft caps, and estimates throughput from a (plain_ms, row_ms) cost model.
 * This is a candidate-quality tool: the cost model is NOT a measured throughput.
 *   pld_replay IDFILE [plain_ms row_ms min_run]
 * IDFILE: line 1 prompt token ids, line 2 greedy continuation ids. */
#include "../ds4_tokidx.h"
#include "../ds4_specctl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t *readline_ids(FILE *f, uint32_t *n) {
    size_t cap = 1024, len = 0; uint32_t *v = malloc(cap * 4); int c; long x;
    while (fscanf(f, "%ld", &x) == 1) {
        if (len == cap) v = realloc(v, (cap *= 2) * 4);
        v[len++] = (uint32_t)x;
        c = fgetc(f); if (c == '\n') break;
    }
    *n = (uint32_t)len; return v;
}

static uint32_t legacy(const uint32_t *v, uint32_t H, int *out, uint32_t kmax, uint32_t min_run) {
    if (H < 16 || !kmax) return 0;
    const uint32_t n = 4, lo = H > 131072u ? H - 131072u : 0u;
    for (uint32_t j = H - n - 1u; j + 1u > lo + 1u; j--) {
        uint32_t k = 0;
        while (k < n && v[j + k] == v[H - n + k]) k++;
        if (k == n) {
            uint32_t run = n;
            while (run < 64u && j >= run - n + 1u && v[j + n - 1u - run] == v[H - 1u - run]) run++;
            if (run < min_run) return 0;
            uint32_t c = 0;
            while (c < kmax && j + n + c < H) { out[c] = (int)v[j + n + c]; c++; }
            return c;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    double plain = argc > 2 ? atof(argv[2]) : 25.2, row = argc > 3 ? atof(argv[3]) : 19.5;
    uint32_t min_run = argc > 4 ? (uint32_t)atoi(argv[4]) : 24;
    FILE *f = fopen(argv[1], "r"); if (!f) return 2;
    uint32_t np, ng; uint32_t *pr = readline_ids(f, &np), *gen = readline_ids(f, &ng);
    printf("%s prompt %u gen %u | plain %.1f ms, row %.1f ms, min_run %u\n", argv[1], np, ng, plain, row, min_run);
    printf("%-8s %4s | %6s %7s %7s %6s %8s %8s\n", "proposer", "cap", "cycles", "drafted", "accept", "tok/cy", "est t/s", "vs plain");
    const uint32_t caps[] = {4, 7, 15, 31, 63};
    for (int which = 0; which < 3; which++) for (unsigned ci = 0; ci < (which == 2 ? 1u : 5u); ci++) {
        uint32_t kmax = which == 2 ? 63u : caps[ci], cap = np + ng + 16;
        ds4_specctl ctl; ds4_specctl_init(&ctl, (float)plain, (float)row); uint32_t cur_run = 0, cur_k = 0;
        uint32_t *hist = malloc(cap * 4); memcpy(hist, pr, np * 4);
        uint32_t H = np, i = 0, cycles = 0, drafted = 0, acc = 0;
        double t = 0; ds4_tokidx ix; ds4_tokidx_init(&ix, cap);
        for (uint32_t k = 0; k < np; k++) ds4_tokidx_append(&ix, pr[k]);
        int d[64];
        while (i < ng) {
            uint32_t c;
            /* the pending token (first token of the cycle) is gen[i], already part of the history in
             * the live engine; mimic that: history includes it, the draft follows it */
            hist[H] = gen[i];
            if (which == 0) c = legacy(hist, H + 1, d, kmax, min_run);
            else {
                ds4_tokidx_hit hit; ds4_tokidx_append(&ix, gen[i]);
                c = ds4_tokidx_propose(&ix, d, kmax, which == 2 ? 4u : min_run, 64, &hit);
                ds4_tokidx_truncate(&ix, H);
                if (which == 2 && c) { cur_run = hit.run; c = ds4_specctl_choose(&ctl, hit.run, c, NULL); cur_k = c; }
            }
            uint32_t a = 0;
            while (a < c && i + 1 + a < ng && (uint32_t)d[a] == gen[i + 1 + a]) a++;
            if (c) { t += plain + row * c; cycles++; drafted += c; acc += a; if (which == 2) ds4_specctl_note(&ctl, cur_run, cur_k, a); }
            else t += plain;
            uint32_t commit = 1 + a; if (i + commit > ng) commit = ng - i;
            for (uint32_t k = 0; k < commit; k++) { hist[H] = gen[i + k]; ds4_tokidx_append(&ix, gen[i + k]); H++; }
            i += commit;
        }
        double tps = ng / t * 1000.0;
        printf("%-8s %4u | %6u %7u %6.0f%% %6.2f %8.1f %7.2fx\n", which == 2 ? "ctl" : which ? "index" : "legacy", kmax, cycles, drafted,
               drafted ? 100.0 * acc / drafted : 0.0, (double)ng / (cycles + (ng - (acc + cycles)) ), tps, tps / (1000.0 / plain));
        ds4_tokidx_free(&ix); free(hist);
    }
    return 0;
}
