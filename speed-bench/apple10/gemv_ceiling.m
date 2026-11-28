// Apple10 GEMV ceiling probe: can the M5 neural accelerators (MetalPerformancePrimitives
// matmul2d) stream weights faster than plain SIMD code for a single activation vector?
// Weights: R x K row-major (half or int8), R*K far above any cache. Activations: 8 x K half,
// only row 0 nonzero (single-token decode padded to the 8-wide tile). Reports GB/s of weights.
// Build: cc -O2 -fobjc-arc -framework Metal -framework Foundation gemv_ceiling.m -o gemv_ceiling
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

static NSString *src = @
"#include <metal_stdlib>\n#include <metal_tensor>\n"
"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
"using namespace metal;\nusing namespace mpp::tensor_ops;\n"
"constant int K [[function_constant(0)]];\n"
// SIMD: one simdgroup per row pair, 8-byte (4 x half) loads per lane.
"kernel void simd_f16(device const half *w [[buffer(0)]], device const half *x [[buffer(1)]], device float *o [[buffer(2)]],\n"
"    uint tg [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"  const uint r0 = (tg * 4u + sg) * 2u;\n"
"  device const half4 *w0 = (device const half4 *)(w + (ulong)r0 * K), *w1 = (device const half4 *)(w + (ulong)(r0 + 1) * K);\n"
"  device const half4 *x4 = (device const half4 *)x; float a = 0, b = 0;\n"
"  for (int i = l; i < K / 4; i += 32) { const float4 xv = float4(x4[i]); a += dot(float4(w0[i]), xv); b += dot(float4(w1[i]), xv); }\n"
"  a = simd_sum(a); b = simd_sum(b); if (l == 0) { o[r0] = a; o[r0 + 1] = b; } }\n"
"kernel void simd_i8(device const char *w [[buffer(0)]], device const half *x [[buffer(1)]], device float *o [[buffer(2)]],\n"
"    uint tg [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"  const uint r0 = (tg * 4u + sg) * 2u;\n"
"  device const char4 *w0 = (device const char4 *)(w + (ulong)r0 * K), *w1 = (device const char4 *)(w + (ulong)(r0 + 1) * K);\n"
"  device const half4 *x4 = (device const half4 *)x; float a = 0, b = 0;\n"
"  for (int i = l; i < K / 4; i += 32) { const float4 xv = float4(x4[i]); a += dot(float4(w0[i]), xv); b += dot(float4(w1[i]), xv); }\n"
"  a = simd_sum(a); b = simd_sum(b); if (l == 0) { o[r0] = a; o[r0 + 1] = b; } }\n"
// TensorOps: each simdgroup a 32-row tile of the right operand (weights, transposed), left = 8 x K activations.
"template <typename WT> void mpp_body(device const WT *w, device const half *x, device float *o, uint tile, uint R) {\n"
"  auto tW = tensor((device WT *)w, dextents<int32_t, 2>(K, (int)R), array<int, 2>({1, K}));\n"
"  auto tX = tensor((device half *)x, dextents<int32_t, 2>(K, 8), array<int, 2>({1, K}));\n"
"  auto tO = tensor(o, dextents<int32_t, 2>((int)R, 8), array<int, 2>({1, (int)R}));\n"
"  matmul2d<matmul2d_descriptor(8, 32, dynamic_extent, false, true, true), execution_simdgroup> mm;\n"
"  auto mW = tW.slice(0, (int)tile * 32); auto mO = tO.slice((int)tile * 32, 0);\n"
"  mm.run(tX, mW, mO); }\n"
"kernel void mpp_f16(device const half *w [[buffer(0)]], device const half *x [[buffer(1)]], device float *o [[buffer(2)]],\n"
"    constant uint &R [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"  mpp_body<half>(w, x, o, tg * 4u + sg, R); }\n"
"kernel void mpp_i8(device const char *w [[buffer(0)]], device const half *x [[buffer(1)]], device float *o [[buffer(2)]],\n"
"    constant uint &R [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"  mpp_body<int8_t>((device const int8_t *)w, x, o, tg * 4u + sg, R); }\n";

int main(int argc, char **argv) {
    @autoreleasepool {
        const int K = argc > 1 ? atoi(argv[1]) : 5120;
        const uint32_t R = argc > 2 ? (uint32_t)atoi(argv[2]) : 65536;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion4_0;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
        MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
        [fc setConstantValue:&K type:MTLDataTypeInt atIndex:0];
        const size_t wh = (size_t)R * K * 2, wi = (size_t)R * K;
        id<MTLBuffer> bh = [dev newBufferWithLength:wh options:MTLResourceStorageModeShared];
        id<MTLBuffer> bi = [dev newBufferWithLength:wi options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)8 * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:(size_t)8 * R * 4 options:MTLResourceStorageModeShared];
        uint16_t *h = bh.contents; int8_t *c = bi.contents; uint16_t *xx = bx.contents;
        for (size_t i = 0; i < (size_t)R * K; i++) { h[i] = 0x3c00 ^ (uint16_t)((i * 2654435761u) >> 22 & 0x3ff); c[i] = (int8_t)((i * 2654435761u) >> 24); }
        memset(xx, 0, (size_t)8 * K * 2);
        for (int i = 0; i < K; i++) xx[i] = 0x3800;   /* row 0 = 0.5, rows 1..7 zero */
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const char *names[] = {"simd_f16", "mpp_f16", "simd_i8", "mpp_i8"};
        for (int k = 0; k < 4; k++) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:names[k]] constantValues:fc error:&err];
            id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!ps) { fprintf(stderr, "%s: %s\n", names[k], err.localizedDescription.UTF8String); continue; }
            const bool f16 = k < 2, mpp = k % 2 == 1;
            const size_t bytes = f16 ? wh : wi;
            double best = 1e9, sum = 0; int n = 0;
            for (int rep = 0; rep < 6; rep++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:ps];
                [e setBuffer:(f16 ? bh : bi) offset:0 atIndex:0];
                [e setBuffer:bx offset:0 atIndex:1];
                [e setBuffer:bo offset:0 atIndex:2];
                [e setBytes:&R length:4 atIndex:3];
                /* simd: 4 simdgroups x 2 rows per threadgroup; mpp: 4 simdgroups x 32 rows */
                [e dispatchThreadgroups:MTLSizeMake(mpp ? R / 128 : R / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "%s failed\n", names[k]); break; }
                const double s = cb.GPUEndTime - cb.GPUStartTime;
                if (rep) { sum += s; n++; if (s < best) best = s; }
            }
            float *o = bo.contents; double cs = 0; for (uint32_t i = 0; i < R; i++) cs += o[i];
            printf("%-9s K=%d R=%u: best %.3f ms (%.0f GB/s), mean %.0f GB/s, checksum %.6g\n", names[k], K, R,
                   best * 1e3, bytes / best / 1e9, n ? bytes / (sum / n) / 1e9 : 0.0, cs);
        }
    }
    return 0;
}
