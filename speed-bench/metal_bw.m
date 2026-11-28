// Streaming-read bandwidth roofline on this GPU: sums a buffer larger than
// any cache with wide loads. Build: cc -O2 -fobjc-arc -framework Metal -framework Foundation metal_bw.m
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

static const char *src =
"#include <metal_stdlib>\n using namespace metal;\n"
"kernel void rd4(device const float4 *a [[buffer(0)]], device float *o [[buffer(1)]], constant uint &n4 [[buffer(2)]],\n"
"                uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {\n"
"  float4 s = 0; for (uint i = gid; i < n4; i += gs) s += a[i]; o[gid] = s.x + s.y + s.z + s.w; }\n"
"kernel void rd16(device const uint4 *a [[buffer(0)]], device uint *o [[buffer(1)]], constant uint &n4 [[buffer(2)]],\n"
"                uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {\n"
"  uint4 s = 0; for (uint i = gid * 4; i + 3 < n4; i += gs * 4) { s ^= a[i] ^ a[i+1] ^ a[i+2] ^ a[i+3]; } o[gid] = s.x ^ s.y ^ s.z ^ s.w; }\n";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
        const size_t bytes = 4ull << 30;
        id<MTLBuffer> a = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        memset(a.contents, 1, bytes);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        for (int k = 0; k < 2; k++) {
            const char *name = k ? "rd16" : "rd4";
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name]] error:&err];
            const uint threads = 40 * 1024 * 8;
            id<MTLBuffer> o = [dev newBufferWithLength:threads * 4 options:MTLResourceStorageModeShared];
            uint n4 = (uint)(bytes / 16);
            for (int rep = 0; rep < 4; rep++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:ps];
                [e setBuffer:a offset:0 atIndex:0];
                [e setBuffer:o offset:0 atIndex:1];
                [e setBytes:&n4 length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double s = cb.GPUEndTime - cb.GPUStartTime;
                if (rep) printf("%s: %.1f GB/s\n", name, bytes / s / 1e9);
            }
        }
    }
    return 0;
}
