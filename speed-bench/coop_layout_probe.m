// Prints which (dim0, dim1) element each simdgroup lane holds in a MetalPerformancePrimitives
// matmul2d right-input cooperative tensor, to see whether a quantized weight tile can be
// decoded straight into it. Build: cc -O2 -fobjc-arc -framework Metal -framework Foundation coop_layout_probe.m
// Usage: coop_layout_probe [M N K]   (descriptor M x N x K, transpose_right, one simdgroup)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    const int M = argc > 3 ? atoi(argv[1]) : 8, N = argc > 3 ? atoi(argv[2]) : 32, K = argc > 3 ? atoi(argv[3]) : 32;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSString *src = [NSString stringWithFormat:@
            "#include <metal_stdlib>\n#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\nusing namespace mpp::tensor_ops;\n"
            "kernel void probe(device int *out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {\n"
            "  matmul2d<matmul2d_descriptor(%d, %d, %d, false, true, true), execution_simdgroup> mm;\n"
            "  auto rb = mm.get_right_input_cooperative_tensor<half, half, float>();\n"
            "  out[0] = rb.get_capacity();\n"
            "  for (uint16_t i = 0; i < rb.get_capacity(); ++i) {\n"
            "    auto ix = rb.get_multidimensional_index(i);\n"
            "    out[1 + (lane * 64 + i) * 2 + 0] = ix[0];\n"
            "    out[1 + (lane * 64 + i) * 2 + 1] = ix[1];\n"
            "  }\n"
            "}\n", M, N, K];
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"probe"] error:&err];
        if (!ps) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLBuffer> o = [dev newBufferWithLength:(1 + 32 * 64 * 2) * 4 options:MTLResourceStorageModeShared];
        memset(o.contents, 0xff, o.length);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ps];
        [e setBuffer:o offset:0 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const int *r = (const int *)o.contents;
        const int cap = r[0];
        printf("descriptor M=%d N=%d K=%d (right input, transposed): capacity %d per lane\n", M, N, K, cap);
        for (int lane = 0; lane < 32; lane++) {
            printf("lane %2d:", lane);
            for (int i = 0; i < cap && i < 64; i++) printf(" (%d,%d)", r[1 + (lane * 64 + i) * 2], r[1 + (lane * 64 + i) * 2 + 1]);
            printf("\n");
        }
    }
    return 0;
}
