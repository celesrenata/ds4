/* Single-token dense matvec bandwidth on GSQ-RCO Coder shapes (Metal).
 * Weights are synthetic (finite Q5_K/Q8_0 blocks); only timing is reported.
 * Usage: coder_dense_bench [iters] */
#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <math.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    struct { const char *name; uint32_t type, in, out, block, bytes; } shapes[] = {
        {"attn_q_b  Q5_K 1280->32768", 13, 1280, 32768, 256, 176},
        {"attn_out_b Q5_K 8192->5120", 13, 8192, 5120, 256, 176},
        {"shexp_gate Q5_K 5120->2304", 13, 5120, 2304, 256, 176},
        {"output    Q5_K 5120->129280", 13, 5120, 129280, 256, 176},
        {"shexp_down Q5_K 2304->5120", 13, 2304, 5120, 256, 176},
        {"attn_q_a  Q8_0 5120->1280", 8, 5120, 1280, 32, 34},
    };
    if (!ds4_gpu_init()) return 1;
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        const uint64_t row = (uint64_t)shapes[s].in / shapes[s].block * shapes[s].bytes;
        const uint64_t bytes = row * shapes[s].out, page = 16384, one = (bytes + page - 1) / page * page;
        /* DS4_DENSE_COLD=1: rotate over >= 1 GiB of copies so every dispatch reads DRAM. */
        const uint64_t copies = getenv("DS4_DENSE_COLD") ? (1ull << 30) / one + 1 : 1, map = one * copies;
        uint8_t *w = mmap(NULL, map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        for (uint64_t i = 0; i < map; i++) w[i] = (uint8_t)(i * 2654435761u >> 13);
        /* keep half-precision scales finite: small positive d/dmin */
        for (uint64_t b = 0; b < copies * (bytes / shapes[s].bytes); b++) {
            uint8_t *blk = w + b / (bytes / shapes[s].bytes) * one + b % (bytes / shapes[s].bytes) * shapes[s].bytes;
            blk[0] = 0x00; blk[1] = 0x20;
            if (shapes[s].type == 13) { blk[2] = 0x00; blk[3] = 0x20; }
        }
        float *x = malloc(shapes[s].in * sizeof(float));
        for (uint32_t i = 0; i < shapes[s].in; i++) x[i] = (float)((i * 7) % 13) / 13.0f - 0.5f;
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(shapes[s].in * 4ull), *yt = ds4_gpu_tensor_alloc(shapes[s].out * 4ull);
        if (!ds4_gpu_set_model_map(w, map) || !ds4_gpu_tensor_write(xt, 0, x, shapes[s].in * 4ull)) return 1;
        double t0 = 0;
        for (int pass = 0; pass < 2; pass++) {
            const int n = pass ? iters : 5;
            ds4_gpu_begin_commands();
            t0 = now_ms();
            for (int k = 0; k < n; k++)
                ds4_gpu_matmul_quant_tensor(yt, w, map, (uint64_t)(k % copies) * one, shapes[s].type, shapes[s].in, shapes[s].out, xt, 1);
            ds4_gpu_end_commands();
        }
        const double ms = (now_ms() - t0) / iters;
        /* checksum of the last dispatch (copy (iters-1) % copies) for kernel A/B correctness */
        float *yo = malloc(shapes[s].out * sizeof(float));
        double cs = 0, ca = 0;
        if (ds4_gpu_tensor_read(yt, 0, yo, shapes[s].out * 4ull))
            for (uint32_t i = 0; i < shapes[s].out; i++) { cs += yo[i] * (double)((i % 7) + 1); ca += fabs(yo[i]); }
        printf("%-30s %8.3f ms  %6.0f GB/s  sum %.9g abs %.9g\n", shapes[s].name, ms, bytes / ms / 1e6, cs, ca);
        free(yo);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(yt); free(x); munmap(w, map);
    }
    return 0;
}
