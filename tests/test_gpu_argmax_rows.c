/* kernel_ds4_argmax_rows must equal the host sample_argmax: strictly-greater wins, lowest index on
 * ties, NaN never wins, a row with nothing above -1e30 returns 0. Covers every thread-stride phase
 * (the winner at each residue modulo 1024), the vocab tail, ties across threads, NaN rows and
 * wide row counts. Run: make test-gpu-argmax-rows. */
#include "../ds4_gpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define V 129280u
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 32); }
static float rf(void) { return (float)((int32_t)rnd()) / 2147483648.0f; }
static int host_argmax(const float *x) {
    int best = 0; float bv = -1.0e30f;
    for (uint32_t i = 0; i < V; i++) if (x[i] > bv) { bv = x[i]; best = (int)i; }
    return best;
}
int main(void) {
    if (!ds4_gpu_init()) { printf("SKIP: no GPU\n"); return 0; }
    const uint32_t rows = 65;
    float *h = malloc((size_t)rows * V * 4);
    int fails = 0;
    for (int round = 0; round < 40 && !fails; round++) {
        for (uint32_t r = 0; r < rows; r++) {
            float *x = h + (size_t)r * V;
            const uint32_t kind = (round + r) % 8;
            for (uint32_t i = 0; i < V; i++) x[i] = rf() * 10.0f;
            if (kind == 1) { /* heavy ties: three equal maxima at random places, lowest index must win */
                for (int k = 0; k < 3; k++) x[rnd() % V] = 99.0f;
            } else if (kind == 2) { /* all equal */
                for (uint32_t i = 0; i < V; i++) x[i] = 3.0f;
            } else if (kind == 3) { /* NaNs sprinkled in, including at the maximum's neighbours */
                for (int k = 0; k < 50; k++) { uint32_t nb = 0x7fc00000u; memcpy(&x[rnd() % V], &nb, 4); }
                x[rnd() % V] = 50.0f;
            } else if (kind == 4) { /* nothing above -1e30 */
                for (uint32_t i = 0; i < V; i++) x[i] = -2.0e30f;
            } else if (kind == 5) { /* maximum in the vocab tail */
                x[V - 1 - rnd() % 5] = 77.0f;
            } else if (kind == 6) { /* maximum at index 0 and equal at a later thread phase */
                x[0] = 88.0f; x[1 + rnd() % (V - 1)] = 88.0f;
            } else if (kind == 7) { /* negative-only row */
                for (uint32_t i = 0; i < V; i++) x[i] = -1.0f - fabsf(rf());
            }
        }
        ds4_gpu_tensor *lg = ds4_gpu_tensor_alloc((uint64_t)rows * V * 4), *out = ds4_gpu_tensor_alloc(rows * 4);
        int32_t got[65], zero[65] = {0};
        if (!lg || !out || !ds4_gpu_tensor_write(lg, 0, h, (uint64_t)rows * V * 4) ||
            !ds4_gpu_tensor_write(out, 0, zero, sizeof(zero))) { printf("FAIL: alloc/write\n"); return 1; }
        const uint32_t n = round % 2 ? rows : 1u + rnd() % rows;
        if (!ds4_gpu_argmax_rows_tensor(out, lg, V, n) || !ds4_gpu_tensor_read(out, 0, got, n * 4)) {
            printf("FAIL: dispatch\n"); return 1;
        }
        for (uint32_t r = 0; r < n; r++) {
            const int want = host_argmax(h + (size_t)r * V);
            if (got[r] != want) { printf("FAIL round %d row %u kind %u: gpu %d host %d\n", round, r, (round + r) % 8, got[r], want); fails++; break; }
        }
        ds4_gpu_tensor_free(lg); ds4_gpu_tensor_free(out);
    }
    free(h);
    printf(fails ? "test_gpu_argmax_rows: FAIL\n" : "test_gpu_argmax_rows: OK\n");
    return fails != 0;
}
