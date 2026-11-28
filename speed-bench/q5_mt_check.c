/* Checks the Q5_K small-batch kernel against the single-token kernel, row by row
 * and token by token (bitwise), and times both. Synthetic Q5_K weights.
 * Usage: q5_mt_check [in out ntok] */
#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <math.h>
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int argc, char **argv) {
    const uint32_t in = argc > 1 ? atoi(argv[1]) : 5120, out = argc > 2 ? atoi(argv[2]) : 2304, nt = argc > 3 ? atoi(argv[3]) : 6;
    const uint64_t row = in / 256 * 176, bytes = row * out, map = (bytes + 16383) / 16384 * 16384;
    uint8_t *w = mmap(NULL, map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    for (uint64_t i = 0; i < map; i++) w[i] = (uint8_t)(i * 2654435761u >> 13);
    for (uint64_t b = 0; b < bytes / 176; b++) { uint8_t *k = w + b * 176; k[0] = 0; k[1] = 0x20; k[2] = 0; k[3] = 0x20; }
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(w, map)) return 1;
    float *x = malloc((size_t)nt * in * 4), *y = malloc((size_t)nt * out * 4), *y1 = malloc((size_t)out * 4);
    for (uint64_t i = 0; i < (uint64_t)nt * in; i++) x[i] = (float)((i * 7919) % 101) / 101.0f - 0.5f;
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)nt * in * 4), *yt = ds4_gpu_tensor_alloc((uint64_t)nt * out * 4);
    ds4_gpu_tensor *x1 = ds4_gpu_tensor_alloc((uint64_t)in * 4), *y1t = ds4_gpu_tensor_alloc((uint64_t)out * 4);
    ds4_gpu_tensor_write(xt, 0, x, (uint64_t)nt * in * 4);
    ds4_gpu_begin_commands(); ds4_gpu_matmul_quant_tensor(yt, w, map, 0, 13, in, out, xt, nt); ds4_gpu_end_commands();
    ds4_gpu_tensor_read(yt, 0, y, (uint64_t)nt * out * 4);
    uint64_t mism = 0; double maxrel = 0, se = 0, sr = 0;
    for (uint32_t t = 0; t < nt; t++) {
        ds4_gpu_tensor_write(x1, 0, x + (uint64_t)t * in, (uint64_t)in * 4);
        ds4_gpu_begin_commands(); ds4_gpu_matmul_quant_tensor(y1t, w, map, 0, 13, in, out, x1, 1); ds4_gpu_end_commands();
        ds4_gpu_tensor_read(y1t, 0, y1, (uint64_t)out * 4);
        for (uint32_t r = 0; r < out; r++) { const float a = y1[r], b = y[(uint64_t)t * out + r]; if (memcmp(&a, &b, 4)) mism++;
            const double d = fabs((double)a - b) / (fabs((double)a) + 1e-3); if (d > maxrel) maxrel = d;
            se += ((double)a - b) * ((double)a - b); sr += (double)a * a; }
    }
    double t0; const int it = 300;
    ds4_gpu_begin_commands(); t0 = now_ms(); for (int k = 0; k < it; k++) ds4_gpu_matmul_quant_tensor(yt, w, map, 0, 13, in, out, xt, nt); ds4_gpu_end_commands();
    const double ms = (now_ms() - t0) / it;
    printf("in %u out %u ntok %u: relrms %.2e maxrel %.2e mismatches %llu of %llu, %.3f ms (%.0f GB/s weights)\n", in, out, nt,
           sqrt(se / (sr + 1e-30)), maxrel, (unsigned long long)mism, (unsigned long long)nt * out, ms, bytes / ms / 1e6);
    return mism != 0;
}
