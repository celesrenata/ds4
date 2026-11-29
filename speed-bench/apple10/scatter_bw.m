// Scattered-chunk read bandwidth: does reading expert-sized chunks spread over a
// large buffer (like routed MoE weights in a 70 GB mapping) lose bandwidth vs a
// contiguous read of the same bytes? Build:
//   cc -O2 -fobjc-arc -framework Metal -framework Foundation scatter_bw.m -o scatter_bw
// Usage: scatter_bw [buffer_GiB=24] [chunk_KiB=2640] [chunks=63]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
static const char *src =
"#include <metal_stdlib>\n using namespace metal;\n"
"kernel void rd(device const uint4 *a [[buffer(0)]], device uint *o [[buffer(1)]],\n"
"               constant ulong *starts [[buffer(2)]], constant uint &chunk16 [[buffer(3)]],\n"
"               uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]]) {\n"
"  device const uint4 *c = a + starts[tg.y];\n"
"  uint4 s = 0; for (uint i = tg.x * 256 + t; i < chunk16; i += ntg.x * 256) s ^= c[i];\n"
"  if ((s.x ^ s.y ^ s.z ^ s.w) == 0x12345678u) o[0] = 1; }\n";
int main(int argc, char **argv) {
    @autoreleasepool {
        const size_t gib = argc > 1 ? atoi(argv[1]) : 24;
        const size_t chunk = (size_t)(argc > 2 ? atoi(argv[2]) : 2640) << 10;
        const uint nch = argc > 3 ? atoi(argv[3]) : 63;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
        size_t bytes = gib << 30;
        id<MTLBuffer> a;
        if (argc > 4) {
            int fd = open(argv[4], O_RDONLY); struct stat st; fstat(fd, &st);
            bytes = (size_t)st.st_size & ~(size_t)16383;
            void *m = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
            if (m == MAP_FAILED) { perror("mmap"); return 1; }
            a = [dev newBufferWithBytesNoCopy:m length:bytes options:MTLResourceStorageModeShared deallocator:nil];
            printf("mapped %s (%.1f GiB)\n", argv[4], bytes / 1073741824.0);
        } else {
            a = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (a) memset(a.contents, 1, bytes);
        }
        if (!a) { fprintf(stderr, "alloc failed\n"); return 1; }
        id<MTLBuffer> o = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        uint64_t *starts = malloc(nch * sizeof(uint64_t));
        const uint chunk16 = (uint)(chunk / 16);
        for (int mode = 0; mode < 2; mode++) {
            double best = 1e30;
            for (int rep = 0; rep < 20; rep++) {
                srand(rep + 1);
                for (uint i = 0; i < nch; i++) {
                    size_t off = mode ? ((size_t)rand() * 4096u) % (bytes - chunk) : (size_t)i * chunk + (size_t)rep * nch * chunk % (bytes / 2);
                    starts[i] = (off & ~(size_t)4095) / 16;
                }
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:ps];
                [e setBuffer:a offset:0 atIndex:0];
                [e setBuffer:o offset:0 atIndex:1];
                [e setBytes:starts length:nch * sizeof(uint64_t) atIndex:2];
                [e setBytes:&chunk16 length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(64, nch, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                if (ms < best) best = ms;
            }
            printf("%s: %u chunks x %zu KiB: best %.3f ms, %.0f GB/s\n", mode ? "scattered " : "contiguous",
                   nch, chunk >> 10, best, (double)nch * chunk / best / 1e6);
        }
    }
    return 0;
}
