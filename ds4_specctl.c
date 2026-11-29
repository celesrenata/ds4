#include "ds4_specctl.h"
#include <string.h>

void ds4_specctl_init(ds4_specctl *c, float plain_ms, float row_ms) {
    memset(c, 0, sizeof(*c));
    c->plain_ms = plain_ms;
    c->row_ms = row_ms;
    static const float prior[DS4_SPECCTL_BUCKETS] = {0.35f, 0.5f, 0.75f, 0.96f, 0.998f};
    memcpy(c->prior_mean, prior, sizeof(prior));
    c->prior_weight = 2.0f;
    c->margin = 1.02f;
    c->halve_at = 512;
}

uint32_t ds4_specctl_bucket(uint32_t run) {
    if (run < 8u) return 0;
    if (run < 16u) return 1;
    if (run < 32u) return 2;
    if (run < 64u) return 3;
    return 4;
}

float ds4_specctl_prob(const ds4_specctl *c, uint32_t bucket, uint32_t pos) {
    if (pos >= DS4_SPECCTL_POS) pos = DS4_SPECCTL_POS - 1u;
    /* Hierarchical estimate: the bucket's pooled rate (Beta prior from the run bucket) is the
     * prior for each position, so positions never reached inherit what the bucket has proven. */
    const float pooled = ((float)c->pool_ok[bucket] + c->prior_mean[bucket] * c->prior_weight) /
                         ((float)c->pool_tried[bucket] + c->prior_weight);
    const float t = (float)c->tried[bucket][pos], o = (float)c->ok[bucket][pos];
    return (o + pooled * c->prior_weight) / (t + c->prior_weight);
}

uint32_t ds4_specctl_choose(const ds4_specctl *c, uint32_t run, uint32_t kmax, float *expected_tps) {
    const uint32_t b = ds4_specctl_bucket(run);
    if (kmax > DS4_SPECCTL_POS) kmax = DS4_SPECCTL_POS;
    const float base = 1.0f / c->plain_ms;
    float best = base * c->margin, surv = 1.0f, exp_tok = 1.0f;
    uint32_t best_k = 0;
    for (uint32_t k = 1; k <= kmax; k++) {
        surv *= ds4_specctl_prob(c, b, k - 1u);
        exp_tok += surv;
        const float cost = c->has_table ? c->cost_ms[k] : c->plain_ms + c->row_ms * (float)k;
        const float rate = exp_tok / cost;
        if (rate > best) { best = rate; best_k = k; }
    }
    if (expected_tps) *expected_tps = (best_k ? best : base) * 1000.0f;
    return best_k;
}

void ds4_specctl_note(ds4_specctl *c, uint32_t run, uint32_t k, uint32_t accepted) {
    const uint32_t b = ds4_specctl_bucket(run);
    if (accepted > k) accepted = k;
    /* positions up to the first rejection were reached; the rejected one counts as tried */
    const uint32_t reached = accepted < k ? accepted + 1u : k;
    for (uint32_t i = 0; i < reached && i < DS4_SPECCTL_POS; i++) {
        c->tried[b][i]++;
        if (i < accepted) c->ok[b][i]++;
        c->pool_tried[b]++; if (i < accepted) c->pool_ok[b]++;
        if (c->pool_tried[b] >= 8u * c->halve_at) { c->pool_tried[b] >>= 1; c->pool_ok[b] >>= 1; }
        if (c->tried[b][i] >= c->halve_at) { c->tried[b][i] >>= 1; c->ok[b][i] >>= 1; }
    }
}

void ds4_specctl_set_costs(ds4_specctl *c, const uint16_t *rows, const float *ms, uint32_t n) {
    if (n < 2) return;
    for (uint32_t k = 1; k <= DS4_SPECCTL_POS; k++) {
        const float r = (float)(k + 1u);
        uint32_t i = 1;
        while (i + 1u < n && (float)rows[i] < r) i++;
        const float x0 = (float)rows[i - 1u], x1 = (float)rows[i];
        c->cost_ms[k] = ms[i - 1u] + (ms[i] - ms[i - 1u]) * (r - x0) / (x1 - x0);
    }
    c->cost_ms[0] = c->plain_ms;
    c->has_table = 1;
}

void ds4_specctl_use_m5max_costs(ds4_specctl *c) {
    static const uint16_t rows[] = {2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16, 20, 24, 32, 48, 64};
    static const float ms[] = {41, 62, 70, 88, 98, 108, 202, 214, 225, 218, 266, 302, 348, 324, 527, 535};
    ds4_specctl_set_costs(c, rows, ms, (uint32_t)(sizeof(rows) / sizeof(*rows)));
}
