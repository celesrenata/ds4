/* Session-scoped full-context token index for model-free speculative drafting.
 *
 * Every 4-gram ending at position p is chained through a hash table:
 *   head[hash] -> newest position+1, prev[p] -> older position+1 with the same hash.
 * Append is O(1), truncate (session rewind) undoes inserts exactly, and a lookup
 * walks at most max_probe chain entries, ranking candidates by the length of the
 * matching run behind the suffix (longest wins, most recent breaks ties).
 *
 * The index copies the tokens it covers, so it never reads another session's data.
 * Candidates are suggestions only: the target model verifies every drafted token. */
#ifndef DS4_TOKIDX_H
#define DS4_TOKIDX_H
#include <stdint.h>
#include <stddef.h>

#define DS4_TOKIDX_GRAM 4u
#define DS4_TOKIDX_RUN_CAP 64u

typedef struct {
    uint32_t *tok;
    uint32_t *prev;
    uint32_t *head;
    uint32_t len, cap, mask;
} ds4_tokidx;

typedef struct {
    uint32_t run;     /* matching run length behind the suffix (capped) */
    uint32_t probes;  /* chain entries examined */
    uint32_t avail;   /* tokens available after the chosen occurrence */
    uint32_t pos;     /* end position of the chosen occurrence (valid if run) */
} ds4_tokidx_hit;

int ds4_tokidx_init(ds4_tokidx *ix, uint32_t cap);
void ds4_tokidx_free(ds4_tokidx *ix);
size_t ds4_tokidx_bytes(const ds4_tokidx *ix);
/* Returns 0 on success, -1 when full. */
int ds4_tokidx_append(ds4_tokidx *ix, uint32_t token);
/* Drop tokens at positions >= new_len, undoing their chain inserts. */
void ds4_tokidx_truncate(ds4_tokidx *ix, uint32_t new_len);
/* Make the index equal to tokens[0..n): reuses the common prefix, truncates and
 * appends the rest. Returns 0 on success, -1 if n exceeds capacity. */
int ds4_tokidx_sync(ds4_tokidx *ix, const int *tokens, uint32_t n);
/* Propose up to kmax tokens continuing the index's current suffix. Returns the
 * count (0 when the best run is below min_run). */
uint32_t ds4_tokidx_propose(const ds4_tokidx *ix, int *out, uint32_t kmax,
                            uint32_t min_run, uint32_t max_probe, ds4_tokidx_hit *hit);
#endif
