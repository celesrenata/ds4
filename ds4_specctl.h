/* Count-based adaptive controller for model-free (prompt-lookup) speculation.
 *
 * For each candidate it estimates, per matching-run bucket and draft position, the
 * probability that the token is accepted given all earlier drafts were, from counts of
 * past verified cycles (Beta prior, periodic halving for recency). It then picks the
 * draft length k that maximizes expected committed tokens per millisecond:
 *     E[tokens](k) = 1 + sum_{i<=k} prod_{j<=i} s_j      cost(k) = plain_ms + row_ms(k)
 * and returns 0 (ordinary decode) when no k beats 1 / plain_ms by the margin.
 * Deterministic: no clocks, no randomness. Costs come from the caller's cost table. */
#ifndef DS4_SPECCTL_H
#define DS4_SPECCTL_H
#include <stdint.h>

#define DS4_SPECCTL_BUCKETS 5u
#define DS4_SPECCTL_POS 64u

typedef struct {
    uint32_t tried[DS4_SPECCTL_BUCKETS][DS4_SPECCTL_POS];
    uint32_t ok[DS4_SPECCTL_BUCKETS][DS4_SPECCTL_POS];
    uint32_t pool_tried[DS4_SPECCTL_BUCKETS], pool_ok[DS4_SPECCTL_BUCKETS]; /* all positions pooled */
    float plain_ms;
    float row_ms;          /* incremental cost of one extra verified row */
    float prior_mean[DS4_SPECCTL_BUCKETS]; /* prior acceptance probability per position, by run bucket */
    float prior_weight;    /* pseudo-observations behind the prior */
    float cost_ms[DS4_SPECCTL_POS + 1u]; /* verify cycle ms for k drafted tokens (k+1 rows); valid if has_table */
    int has_table;
    float margin;          /* required gain over ordinary decode, e.g. 1.02 */
    uint32_t halve_at;     /* halve a position's counts when tried reaches this */
} ds4_specctl;

void ds4_specctl_init(ds4_specctl *c, float plain_ms, float row_ms);
uint32_t ds4_specctl_bucket(uint32_t run);
/* Load a measured cost table: verify-cycle ms at the given row counts (ascending, rows >= 2),
 * linearly interpolated; counts beyond the last point extend its slope. Replaces the row_ms model. */
void ds4_specctl_set_costs(ds4_specctl *c, const uint16_t *rows, const float *ms, uint32_t n);
/* The curve measured on the M5 Max for the Coder (docs/PROJECT_CENTURY_BENCHMARKS.md). */
void ds4_specctl_use_m5max_costs(ds4_specctl *c);
/* Estimated acceptance probability of draft position pos (0-based) in the bucket. */
float ds4_specctl_prob(const ds4_specctl *c, uint32_t bucket, uint32_t pos);
/* Best draft length in [0, kmax] for a candidate whose matching run is `run`. */
uint32_t ds4_specctl_choose(const ds4_specctl *c, uint32_t run, uint32_t kmax, float *expected_tps);
/* Record one verified cycle: k tokens drafted, `accepted` of them accepted. */
void ds4_specctl_note(ds4_specctl *c, uint32_t run, uint32_t k, uint32_t accepted);
#endif
