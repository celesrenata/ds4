/* GSQ-RCO Coder routed experts on Metal against a float64 reference.
 *
 * The fixture (tests/coder_expert_fixture.py) holds six real experts per case
 * copied from the checkpoint, covering IQ1_M, IQ2_XS and IQ2_XXS for both
 * gate/up and down, plus the expected output computed with llama.cpp gguf-py
 * dequantizers. The expert count E comes from the fixture (192 for the 1017
 * Coder, 384 for the 1214 GSQ-RCO); experts sit at their real ids inside an
 * E-expert buffer, so the expert-count boundary is exercised. Both the
 * single-token decode path and the batched prefill path are checked.
 *
 * Usage: test_metal_coder_experts FIXTURE
 */
#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { D = 5120, H = 2304, SEL = 6 };
static const float CLAMP = 10.0f;

static void *read_exact(FILE *f, size_t n) {
    void *p = malloc(n);
    if (!p || fread(p, 1, n, f) != n) { fprintf(stderr, "fixture truncated\n"); exit(2); }
    return p;
}

/* Max |a-b| relative to the reference output's RMS: a scale-free bound that
 * tolerates f32 accumulation order but not a wrong scale, sign or codebook. */
static double rel_err(const float *got, const float *want, size_t n) {
    double rms = 0, worst = 0;
    for (size_t i = 0; i < n; i++) rms += (double)want[i] * want[i];
    rms = sqrt(rms / n);
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) return INFINITY;
        const double e = fabs((double)got[i] - want[i]);
        if (e > worst) worst = e;
    }
    return worst / rms;
}

int main(int argc, char **argv) {
    /* DS4_TEST_VERIFY_SCOPE=1: run every batch as a speculative verify step (wide grouped experts above 8 tokens) */
    if (getenv("DS4_TEST_VERIFY_SCOPE")) ds4_gpu_set_verify_scope(1);
    if (argc != 2) { fprintf(stderr, "usage: %s FIXTURE\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    char magic[8];
    uint32_t E, ncase;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "DS4CEXP3", 8) ||
        fread(&E, 4, 1, f) != 1 || fread(&ncase, 4, 1, f) != 1 || E < SEL || E > 4096) {
        fprintf(stderr, "bad fixture\n");
        return 2;
    }
    /* f32 paths measure ~1e-6; the prefill MMA path stages weights and mid in
     * half precision (as llama.cpp's mul_mm does) and measures ~3e-3. */
    const double tol = 2e-5, tol_half = 1e-2;
    int failures = 0;
    for (uint32_t c = 0; c < ncase; c++) {
        struct { uint32_t gt, dt, layer, tokens; uint64_t gbytes, dbytes; } __attribute__((packed)) h;
        int32_t slots[SEL];
        if (fread(&h, sizeof(h), 1, f) != 1 || fread(slots, sizeof(slots), 1, f) != 1) return 2;
        const uint32_t T = h.tokens;
        const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
        const uint64_t gsz = (uint64_t)E * h.gbytes, dsz = (uint64_t)E * h.dbytes;
        const uint64_t up_off = (gsz + page - 1) / page * page;
        const uint64_t down_off = up_off + (gsz + page - 1) / page * page;
        const uint64_t total = down_off + (dsz + page - 1) / page * page;
        uint8_t *model = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (model == MAP_FAILED) { perror("mmap"); return 2; }
        for (int part = 0; part < 3; part++) {
            const uint64_t base = part == 0 ? 0 : part == 1 ? up_off : down_off;
            const uint64_t stride = part == 2 ? h.dbytes : h.gbytes;
            for (int k = 0; k < SEL; k++) {
                void *src = read_exact(f, stride);
                memcpy(model + base + (uint64_t)slots[k] * stride, src, stride);
                free(src);
            }
        }
        /* DS4_TEST_CODER_COLD=N: fill all 192 slots (copies of the 6 real experts)
         * and time N single-token decodes over rotating expert sets, so weights
         * come from DRAM rather than cache. Reported before correctness checks. */
        if (getenv("DS4_TEST_CODER_COLD") && h.tokens == 5) {
            for (int part = 0; part < 3; part++) {
                const uint64_t base = part == 0 ? 0 : part == 1 ? up_off : down_off;
                const uint64_t stride = part == 2 ? h.dbytes : h.gbytes;
                for (int e = 0; e < E; e++)
                    if (e != slots[0] && e != slots[1] && e != slots[2] && e != slots[3] && e != slots[4] && e != slots[5])
                        memcpy(model + base + (uint64_t)e * stride, model + base + (uint64_t)slots[e % SEL] * stride, stride);
            }
        }
        float *x = read_exact(f, sizeof(float) * T * D);
        int32_t *ids = read_exact(f, sizeof(int32_t) * T * SEL);
        float *w = read_exact(f, sizeof(float) * T * SEL);
        float *want = read_exact(f, sizeof(float) * T * D);
        const uint64_t grow = h.gbytes / H, drow = h.dbytes / D;
        bool ok = ds4_gpu_init() && ds4_gpu_set_model_map(model, total);
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(sizeof(float) * T * D);
        ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(int32_t) * T * SEL);
        ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(sizeof(float) * T * SEL);
        ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(sizeof(float) * T * SEL * H);
        ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(sizeof(float) * T * SEL * H);
        ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(sizeof(float) * T * SEL * H);
        ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(sizeof(float) * T * SEL * D);
        ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(float) * T * D);
        ok = ok && xt && it && wt && gate && up && mid && down && out &&
             ds4_gpu_tensor_write(xt, 0, x, sizeof(float) * T * D) &&
             ds4_gpu_tensor_write(it, 0, ids, sizeof(int32_t) * T * SEL) &&
             ds4_gpu_tensor_write(wt, 0, w, sizeof(float) * T * SEL);
        float *got = calloc((size_t)T * D, sizeof(float));
        /* Decode: one token at a time. */
        for (uint32_t t = 0; ok && t < T; t++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, (uint64_t)t * D * 4, (uint64_t)D * 4);
            ds4_gpu_tensor *ir = ds4_gpu_tensor_view(it, (uint64_t)t * SEL * 4, SEL * 4);
            ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt, (uint64_t)t * SEL * 4, SEL * 4);
            ok = xr && ir && wr && ds4_gpu_tensor_fill_f32(out, NAN, D) &&
                 ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down, model, total, 0, up_off, down_off,
                     h.gt, h.dt, h.gbytes, grow, h.dbytes, drow, D, H, D, ir, wr, E, SEL, CLAMP,
                     xr, NULL, 0, true) &&
                 ds4_gpu_tensor_read(out, 0, got + (size_t)t * D, (uint64_t)D * 4);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ir); ds4_gpu_tensor_free(wr);
        }
        const double e1 = ok ? rel_err(got, want, (size_t)T * D) : INFINITY;
        if (ok && getenv("DS4_TEST_CODER_COLD") && T == 5) {
            const int iters = atoi(getenv("DS4_TEST_CODER_COLD"));
            enum { SETS = 32 };
            int32_t idset[SETS * SEL];
            float wset[SETS * SEL];
            for (int k = 0; k < SETS; k++)
                for (int j = 0; j < SEL; j++) { idset[k * SEL + j] = (k * SEL + j * 7) % E; wset[k * SEL + j] = 0.2f; }
            ds4_gpu_tensor *ids_t = ds4_gpu_tensor_alloc(sizeof(idset)), *w_t = ds4_gpu_tensor_alloc(sizeof(wset));
            ok = ids_t && w_t && ds4_gpu_tensor_write(ids_t, 0, idset, sizeof(idset)) && ds4_gpu_tensor_write(w_t, 0, wset, sizeof(wset));
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, 0, (uint64_t)D * 4);
            struct timespec t0, t1;
            for (int pass = 0; ok && pass < 2; pass++) {
                clock_gettime(CLOCK_MONOTONIC, &t0);
                ok = ds4_gpu_begin_commands() != 0;
                for (int k = 0; ok && k < (pass ? iters : SETS); k++) {
                    ds4_gpu_tensor *ir = ds4_gpu_tensor_view(ids_t, (uint64_t)(k % SETS) * SEL * 4, SEL * 4);
                    ds4_gpu_tensor *wr = ds4_gpu_tensor_view(w_t, (uint64_t)(k % SETS) * SEL * 4, SEL * 4);
                    ok = ir && wr && ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down, model, total, 0, up_off, down_off,
                        h.gt, h.dt, h.gbytes, grow, h.dbytes, drow, D, H, D, ir, wr, E, SEL, CLAMP, xr, NULL, 0, true);
                    ds4_gpu_tensor_free(ir); ds4_gpu_tensor_free(wr);
                }
                ok = ok && ds4_gpu_end_commands() != 0;
                clock_gettime(CLOCK_MONOTONIC, &t1);
            }
            const double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / iters;
            const double bytes = (double)SEL * (2.0 * h.gbytes + h.dbytes);
            printf("cold layer %2u gate=%u down=%u: %.3f ms per token-layer, %.0f GB/s\n", h.layer, h.gt, h.dt, ms, bytes / ms / 1e6);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ids_t); ds4_gpu_tensor_free(w_t);
        }
        /* DS4_TEST_CODER_BENCH=N: time N single-token decodes of token 0
         * (6 experts: gate+up+down) and report effective weight bandwidth. */
        if (ok && getenv("DS4_TEST_CODER_BENCH") && T == 5) {
            const int iters = atoi(getenv("DS4_TEST_CODER_BENCH"));
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, 0, (uint64_t)D * 4);
            ds4_gpu_tensor *ir = ds4_gpu_tensor_view(it, 0, SEL * 4);
            ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt, 0, SEL * 4);
            for (int pass = 0; ok && pass < 2; pass++) {
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                ok = ds4_gpu_begin_commands() != 0;
                for (int k = 0; ok && k < (pass ? iters : 3); k++)
                    ok = ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down, model, total, 0, up_off, down_off,
                        h.gt, h.dt, h.gbytes, grow, h.dbytes, drow, D, H, D, ir, wr, E, SEL, CLAMP,
                        xr, NULL, 0, true);
                ok = ok && ds4_gpu_end_commands() != 0;
                clock_gettime(CLOCK_MONOTONIC, &t1);
                if (pass) {
                    const double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / iters;
                    const double bytes = (double)SEL * (2.0 * h.gbytes + h.dbytes);
                    printf("bench layer %2u gate=%u down=%u: %.3f ms per token-layer, %.0f GB/s\n",
                           h.layer, h.gt, h.dt, ms, bytes / ms / 1e6);
                }
            }
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ir); ds4_gpu_tensor_free(wr);
        }
        if (ok && getenv("DS4_TEST_CODER_BENCH") && T == 5) {
            const int iters = atoi(getenv("DS4_TEST_CODER_BENCH"));
            struct timespec t0, t1;
            bool hm = false;
            for (int pass = 0; ok && pass < 2; pass++) {
                clock_gettime(CLOCK_MONOTONIC, &t0);
                ok = ds4_gpu_begin_commands() != 0;
                for (int k = 0; ok && k < (pass ? iters : 3); k++)
                    ok = ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, total, 0, up_off, down_off,
                        h.gt, h.dt, h.gbytes, grow, h.dbytes, drow, D, H, D, it, wt, E, SEL, CLAMP, xt, 0, T, &hm, true);
                ok = ok && ds4_gpu_end_commands() != 0;
                clock_gettime(CLOCK_MONOTONIC, &t1);
            }
            const double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / iters;
            printf("bench batch T=5 layer %2u: %.3f ms per layer (%.3f ms per token)\n", h.layer, ms, ms / 5);
        }
        /* Mixed routing (2 tokens): one shared expert, every other expert routed
         * once (copies of real experts in unused slots), so the grouped small-batch
         * kernels' one-token path is covered. Reference: the per-token decode path,
         * itself checked against the float64 reference above. */
        double e3 = 0.0;
        if (ok && T >= 2) {
            int32_t cpy[SEL];
            int nc = 0;
            for (int e = 0; e < E && nc < SEL; e++) {
                bool used = false;
                for (int k = 0; k < SEL; k++) used |= slots[k] == e;
                if (!used) cpy[nc++] = e;
            }
            for (int part = 0; part < 3; part++) {
                const uint64_t base = part == 0 ? 0 : part == 1 ? up_off : down_off;
                const uint64_t stride = part == 2 ? h.dbytes : h.gbytes;
                for (int k = 1; k < SEL; k++)
                    memcpy(model + base + (uint64_t)cpy[k] * stride, model + base + (uint64_t)slots[k] * stride, stride);
            }
            int32_t mids[2 * SEL];
            for (int k = 0; k < SEL; k++) { mids[k] = slots[k]; mids[SEL + k] = k == 0 ? slots[0] : cpy[k]; }
            ds4_gpu_tensor *it2 = ds4_gpu_tensor_alloc(sizeof(mids));
            ds4_gpu_tensor *x2 = ds4_gpu_tensor_view(xt, 0, (uint64_t)2 * D * 4);
            float *ref = calloc((size_t)2 * D, sizeof(float)), *bat = calloc((size_t)2 * D, sizeof(float));
            bool hm2 = false;
            ok = it2 && x2 && ref && bat && ds4_gpu_tensor_write(it2, 0, mids, sizeof(mids));
            for (uint32_t t = 0; ok && t < 2; t++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, (uint64_t)t * D * 4, (uint64_t)D * 4);
                ds4_gpu_tensor *ir = ds4_gpu_tensor_view(it2, (uint64_t)t * SEL * 4, SEL * 4);
                ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt, (uint64_t)t * SEL * 4, SEL * 4);
                ok = xr && ir && wr && ds4_gpu_begin_commands() &&
                     ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down, model, total, 0, up_off, down_off,
                         h.gt, h.dt, h.gbytes, grow, h.dbytes, drow, D, H, D, ir, wr, E, SEL, CLAMP,
                         xr, NULL, 0, true) &&
                     ds4_gpu_end_commands() && ds4_gpu_tensor_read(out, 0, ref + (size_t)t * D, (uint64_t)D * 4);
                ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ir); ds4_gpu_tensor_free(wr);
            }
            ok = ok && ds4_gpu_tensor_fill_f32(out, NAN, 2 * D) &&
                 ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, total, 0, up_off, down_off,
                     h.gt, h.dt, h.gbytes, grow, h.dbytes, drow, D, H, D, it2, wt, E, SEL, CLAMP,
                     x2, 0, 2, &hm2, true) &&
                 ds4_gpu_tensor_read(out, 0, bat, sizeof(float) * 2 * D);
            e3 = ok ? rel_err(bat, ref, (size_t)2 * D) : INFINITY;
            ds4_gpu_tensor_free(it2); ds4_gpu_tensor_free(x2); free(ref); free(bat);
        }
        /* Wide verify: the first 24 tokens as one batch (9..31 tokens per expert take the grouped
         * kernels' token chunks inside a verify step), against the same float64 reference rows. */
        double e4 = 0.0;
        if (ok && T >= 24) {
            const uint32_t T24 = 24;
            ds4_gpu_tensor *x24 = ds4_gpu_tensor_view(xt, 0, (uint64_t)T24 * D * 4);
            ds4_gpu_tensor *i24 = ds4_gpu_tensor_view(it, 0, (uint64_t)T24 * SEL * 4);
            ds4_gpu_tensor *w24 = ds4_gpu_tensor_view(wt, 0, (uint64_t)T24 * SEL * 4);
            bool hm4 = false;
            ok = x24 && i24 && w24 && ds4_gpu_tensor_fill_f32(out, NAN, T24 * D) &&
                 ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, total, 0, up_off, down_off,
                     h.gt, h.dt, h.gbytes, grow, h.dbytes, drow, D, H, D, i24, w24, E, SEL, CLAMP,
                     x24, 0, T24, &hm4, true) &&
                 ds4_gpu_tensor_read(out, 0, got, sizeof(float) * T24 * D);
            e4 = ok ? rel_err(got, want, (size_t)T24 * D) : INFINITY;
            if (hm4) e4 = e4 <= tol_half ? 0.0 : e4;
            ds4_gpu_tensor_free(x24); ds4_gpu_tensor_free(i24); ds4_gpu_tensor_free(w24);
        }
        /* Prefill: all tokens in one batched dispatch. */
        bool half_mid = false;
        ok = ok && ds4_gpu_tensor_fill_f32(out, NAN, T * D) &&
             ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, total, 0, up_off, down_off,
                 h.gt, h.dt, h.gbytes, grow, h.dbytes, drow, D, H, D, it, wt, E, SEL, CLAMP,
                 xt, 0, T, &half_mid, true) &&
             ds4_gpu_tensor_read(out, 0, got, sizeof(float) * T * D);
        const double e2 = ok ? rel_err(got, want, (size_t)T * D) : INFINITY;
        const bool pass = ok && e1 <= tol && e2 <= (half_mid ? tol_half : tol) && e3 <= tol && e4 <= tol;
        printf("case %u T=%2u layer %2u gate=%u down=%u decode_err=%.3g batch_err=%.3g mixed_err=%.3g wide24_err=%.3g half_mid=%d %s\n",
               c, T, h.layer, h.gt, h.dt, e1, e2, e3, e4, (int)half_mid, pass ? "PASS" : "FAIL");
        failures += !pass;
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
        ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
        ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
        free(x); free(ids); free(w); free(want); free(got);
        munmap(model, total);
    }
    fclose(f);
    printf("GSQ-RCO Coder routed experts: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
