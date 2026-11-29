#include "ds4_specctl.h"
#include <string.h>

void ds4_specctl_init(ds4_specctl *c, float plain_ms, float row_ms) {
    memset(c, 0, sizeof(*c));
    c->plain_ms = plain_ms;
    c->row_ms = row_ms;
    static const float prior[DS4_SPECCTL_BUCKETS] = {0.35f, 0.5f, 0.7f, 0.85f, 0.92f};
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
        const float rate = exp_tok / (c->plain_ms + c->row_ms * (float)k);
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
