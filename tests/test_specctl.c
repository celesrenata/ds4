/* Unit tests for ds4_specctl: expected-value draft length selection and count learning. */
#include "../ds4_specctl.h"
#include <stdio.h>
#include <string.h>
static int fails;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL: %s\n", msg); fails++; } } while (0)
int main(void) {
    ds4_specctl c;
    /* 1. cheap rows, long run, fresh prior: drafts a long block */
    ds4_specctl_init(&c, 25.2f, 3.0f);
    uint32_t k = ds4_specctl_choose(&c, 64, 31, NULL);
    CHECK(k >= 8, "cheap rows + long run should draft long");
    /* 2. expensive rows, short run, fresh prior: stays on ordinary decode */
    ds4_specctl_init(&c, 25.2f, 19.5f);
    CHECK(ds4_specctl_choose(&c, 5, 31, NULL) == 0, "short run with expensive rows should not draft");
    /* 3. learning: bucket that always accepts 15 drafts grows toward 15, always rejecting shrinks to 0 */
    ds4_specctl_init(&c, 25.2f, 8.0f);
    for (int i = 0; i < 200; i++) ds4_specctl_note(&c, 40, 15, 15);
    uint32_t kk = ds4_specctl_choose(&c, 40, 31, NULL);
    CHECK(kk >= 15, "always-accepting bucket should draft at least what it proved");
    for (int i = 0; i < 400; i++) ds4_specctl_note(&c, 40, 15, 0);
    CHECK(ds4_specctl_choose(&c, 40, 31, NULL) == 0, "always-rejecting bucket should stop drafting");
    /* 4. position profile: accepts exactly 4 then rejects the 5th -> k settles near 4 */
    ds4_specctl_init(&c, 25.2f, 8.0f);
    for (int i = 0; i < 300; i++) ds4_specctl_note(&c, 20, 12, 4);
    kk = ds4_specctl_choose(&c, 20, 31, NULL);
    CHECK(kk >= 4 && kk <= 5, "k should settle at the proven prefix length");
    /* 5. isolation between buckets */
    CHECK(ds4_specctl_prob(&c, 4, 0) > 0.9f, "untouched bucket keeps its prior");
    /* 6. determinism */
    ds4_specctl d = c; 
    CHECK(ds4_specctl_choose(&d, 20, 31, NULL) == ds4_specctl_choose(&c, 20, 31, NULL), "deterministic");
    /* 7. halving keeps probabilities bounded and recency-weighted */
    ds4_specctl_init(&c, 25.2f, 8.0f);
    for (int i = 0; i < 5000; i++) ds4_specctl_note(&c, 40, 1, 1);
    for (int i = 0; i < 600; i++) ds4_specctl_note(&c, 40, 1, 0);
    CHECK(ds4_specctl_prob(&c, 3, 0) < 0.5f, "recent rejections must outweigh old acceptances");
    /* 8. measured cost table: perfect acceptance takes the widest block; 85% per-position acceptance stops short;
     * a table with a cliff makes 9-31 rows unattractive against 8 */
    ds4_specctl_init(&c, 22.2f, 0.0f); ds4_specctl_use_m5max_costs(&c);
    for (int i = 0; i < 300; i++) ds4_specctl_note(&c, 64, 63, 63);
    CHECK(ds4_specctl_choose(&c, 64, 63, NULL) == 63, "perfect acceptance should draft the widest block");
    ds4_specctl_init(&c, 22.2f, 0.0f); ds4_specctl_use_m5max_costs(&c);
    for (int i = 0; i < 300; i++) ds4_specctl_note(&c, 64, 63, 20);
    kk = ds4_specctl_choose(&c, 64, 63, NULL);
    CHECK(kk < 12, "20 proven positions should not buy a 24-row verify");
    CHECK(c.cost_ms[7] > 100 && c.cost_ms[7] < 112 && c.cost_ms[8] > 190, "table keeps the cliff after 8 rows");
    printf(fails ? "test_specctl: FAIL\n" : "test_specctl: OK\n");
    return fails != 0;
}
