#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// Right operand (weights) packed in device memory, extents (K, N); left activations half (K, M=8).
template <typename WT, int NR>
inline void probe_body(device uchar *w, device half *x, device float *o, uint tg, int K) {
    tensor<device WT, extents<int32_t, 2304, 5120 * 6>> tW(w, extents<int32_t, 2304, 5120 * 6>());
    auto tX = tensor(x, dextents<int32_t, 2>(K, 8));
    auto tO = tensor(o, dextents<int32_t, 2>(1 << 20, 8));
    matmul2d<matmul2d_descriptor(8, NR, dynamic_extent, false, true, true), execution_simdgroup> mm;
    auto mW = tW.slice(0, (int)tg * NR);
    auto mO = tO.slice((int)tg * NR, 0);
    mm.run(tX, mW, mO);
}
kernel void probe_u2(device uchar *w [[buffer(0)]], device half *x [[buffer(1)]], device float *o [[buffer(2)]],
                     constant int &K [[buffer(3)]], uint tg [[threadgroup_position_in_grid]]) {
    probe_body<uint2b_format, 32>(w, x, o, tg, K);
}
kernel void probe_u4(device uchar *w [[buffer(0)]], device half *x [[buffer(1)]], device float *o [[buffer(2)]],
                     constant int &K [[buffer(3)]], uint tg [[threadgroup_position_in_grid]]) {
    probe_body<uint4b_format, 32>(w, x, o, tg, K);
}
kernel void probe_i8(device uchar *w [[buffer(0)]], device half *x [[buffer(1)]], device float *o [[buffer(2)]],
                     constant int &K [[buffer(3)]], uint tg [[threadgroup_position_in_grid]]) {
    auto tW = tensor((device int8_t *)w, dextents<int32_t, 2>(K, 1 << 20), array<int, 2>({1, K}));
    auto tX = tensor(x, dextents<int32_t, 2>(K, 8));
    auto tO = tensor(o, dextents<int32_t, 2>(1 << 20, 8));
    matmul2d<matmul2d_descriptor(8, 32, dynamic_extent, false, true, true), execution_simdgroup> mm;
    auto mW = tW.slice(0, (int)tg * 32); auto mO = tO.slice((int)tg * 32, 0);
    mm.run(tX, mW, mO);
}
kernel void probe_f16(device uchar *w [[buffer(0)]], device half *x [[buffer(1)]], device float *o [[buffer(2)]],
                      constant int &K [[buffer(3)]], uint tg [[threadgroup_position_in_grid]]) {
    auto tW = tensor((device half *)w, dextents<int32_t, 2>(K, 1 << 20), array<int, 2>({1, K}));
    auto tX = tensor(x, dextents<int32_t, 2>(K, 8));
    auto tO = tensor(o, dextents<int32_t, 2>(1 << 20, 8));
    matmul2d<matmul2d_descriptor(8, 32, dynamic_extent, false, true, true), execution_simdgroup> mm;
    auto mW = tW.slice(0, (int)tg * 32); auto mO = tO.slice((int)tg * 32, 0);
    mm.run(tX, mW, mO);
}
