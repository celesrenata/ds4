#include "ds4_tokidx.h"
#include <stdlib.h>
#include <string.h>

static uint32_t tokidx_hash(const uint32_t *t, uint32_t mask) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < DS4_TOKIDX_GRAM; i++) {
        h ^= t[i];
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    }
    return (uint32_t)h & mask;
}

int ds4_tokidx_init(ds4_tokidx *ix, uint32_t cap) {
    memset(ix, 0, sizeof(*ix));
    if (cap == 0) return -1;
    uint32_t sz = 1024;
    while (sz < cap && sz < (1u << 30)) sz <<= 1;
    ix->tok = malloc((size_t)cap * sizeof(uint32_t));
    ix->prev = malloc((size_t)cap * sizeof(uint32_t));
    ix->head = calloc(sz, sizeof(uint32_t));
    if (!ix->tok || !ix->prev || !ix->head) { ds4_tokidx_free(ix); return -1; }
    ix->cap = cap;
    ix->mask = sz - 1u;
    return 0;
}

void ds4_tokidx_free(ds4_tokidx *ix) {
    free(ix->tok); free(ix->prev); free(ix->head);
    memset(ix, 0, sizeof(*ix));
}

size_t ds4_tokidx_bytes(const ds4_tokidx *ix) {
    return ((size_t)ix->cap * 2u + (size_t)ix->mask + 1u) * sizeof(uint32_t);
}

int ds4_tokidx_append(ds4_tokidx *ix, uint32_t token) {
    if (ix->len >= ix->cap) return -1;
    const uint32_t p = ix->len++;
    ix->tok[p] = token;
    ix->prev[p] = 0;
    if (p + 1u >= DS4_TOKIDX_GRAM) {
        const uint32_t h = tokidx_hash(ix->tok + p + 1u - DS4_TOKIDX_GRAM, ix->mask);
        ix->prev[p] = ix->head[h];
        ix->head[h] = p + 1u;
    }
    return 0;
}

void ds4_tokidx_truncate(ds4_tokidx *ix, uint32_t new_len) {
    while (ix->len > new_len) {
        const uint32_t p = ix->len - 1u;
        if (p + 1u >= DS4_TOKIDX_GRAM) {
            const uint32_t h = tokidx_hash(ix->tok + p + 1u - DS4_TOKIDX_GRAM, ix->mask);
            /* inserts are undone newest first, so p is always the chain head */
            ix->head[h] = ix->prev[p];
        }
        ix->len--;
    }
}

int ds4_tokidx_sync(ds4_tokidx *ix, const int *tokens, uint32_t n) {
    if (n > ix->cap) return -1;
    uint32_t common = 0;
    const uint32_t lim = ix->len < n ? ix->len : n;
    /* Sessions only append or rewind, so a matching 32-token tail window means the
     * whole common prefix matches (a stale candidate would only cost a wrong guess,
     * never a wrong token, because the target verifies every draft). On a mismatch,
     * fall back to the exact scan. */
    const uint32_t w = lim < 32u ? lim : 32u;
    uint32_t k = 0;
    while (k < w && ix->tok[lim - 1u - k] == (uint32_t)tokens[lim - 1u - k]) k++;
    if (k == w) common = lim;
    else while (common < lim && ix->tok[common] == (uint32_t)tokens[common]) common++;
    ds4_tokidx_truncate(ix, common);
    for (uint32_t i = common; i < n; i++) ds4_tokidx_append(ix, (uint32_t)tokens[i]);
    return 0;
}

uint32_t ds4_tokidx_propose(const ds4_tokidx *ix, int *out, uint32_t kmax,
                            uint32_t min_run, uint32_t max_probe, ds4_tokidx_hit *hit) {
    ds4_tokidx_hit h0 = {0, 0, 0, 0};
    if (hit) *hit = h0;
    const uint32_t len = ix->len;
    if (!kmax || len < 2u * DS4_TOKIDX_GRAM) return 0;
    const uint32_t *t = ix->tok;
    const uint32_t hs = tokidx_hash(t + len - DS4_TOKIDX_GRAM, ix->mask);
    uint32_t best_run = 0, best_q = 0, probes = 0;
    for (uint32_t e = ix->head[hs]; e && probes < max_probe; e = ix->prev[e - 1u]) {
        const uint32_t q = e - 1u;
        if (q >= len - 1u) continue; /* the suffix itself */
        probes++;
        uint32_t run = 0;
        while (run < DS4_TOKIDX_RUN_CAP && run <= q && t[q - run] == t[len - 1u - run]) run++;
        if (run < DS4_TOKIDX_GRAM) continue; /* hash collision */
        if (run > best_run) { best_run = run; best_q = q; }
        if (run >= DS4_TOKIDX_RUN_CAP) break; /* newest occurrence at the cap wins */
    }
    h0.run = best_run; h0.probes = probes;
    if (best_run < min_run || !best_run) { if (hit) *hit = h0; return 0; }
    const uint32_t avail = len - 1u - best_q;
    uint32_t c = avail < kmax ? avail : kmax;
    for (uint32_t i = 0; i < c; i++) out[i] = (int)t[best_q + 1u + i];
    h0.avail = avail; h0.pos = best_q;
    if (hit) *hit = h0;
    return c;
}
