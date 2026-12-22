// SPDX-License-Identifier: MIT
// A small Metal context for bindings (binding.mm, compiled with ARC): device, buffers, pipelines, timed
// runs. Only bindings use it.
#pragma once
#include "plugin.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <functional>

namespace lbb {
namespace mtl {

inline std::string text(NSError* e) { return e ? std::string(e.localizedDescription.UTF8String) : "unknown error"; }

struct Device {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;

    // `metallib`: LBB_METALLIB of lbb_metal_library.
    Device(int index, const char* metallib) {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw Unavailable("no Metal device " + std::to_string(index));
        device = all[index];
        queue = [device newCommandQueue];
        NSError* e = nil;
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(metallib)] error:&e];
        if (!library) throw std::runtime_error("Metal library: " + text(e));
    }

    // Filled with 0xff bytes (NaN), so an output that is never written cannot pass.
    id<MTLBuffer> alloc(size_t bytes) const {
        id<MTLBuffer> b = [device newBufferWithLength:bytes ? bytes : 4 options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("cannot allocate a Metal buffer");
        std::memset(b.contents, 0xff, b.length);
        return b;
    }
    id<MTLBuffer> load(const void* host, size_t bytes) const {
        id<MTLBuffer> b = alloc(bytes);
        std::memcpy(b.contents, host, bytes);
        return b;
    }

    id<MTLComputePipelineState> pipeline(const char* function, MTLFunctionConstantValues* constants = nil) const {
        NSError* e = nil;
        id<MTLFunction> f = constants ? [library newFunctionWithName:@(function) constantValues:constants error:&e]
                                      : [library newFunctionWithName:@(function)];
        id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) throw std::runtime_error(std::string("Metal function ") + function + ": " + text(e));
        return p;
    }

    // lbb_run: `once` encodes one call. The encoder is serial: each dispatch sees what those before it wrote.
    void run(int reps, const std::function<void(id<MTLComputeCommandEncoder>)>& once) const {
        while (reps > 0) {
            @autoreleasepool {
                const int n = reps < 256 ? reps : 256;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int i = 0; i < n; ++i) once(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal run: " + text(cb.error));
                reps -= n;
            }
        }
    }
};

// lbb_hardware of every Metal binding.
inline int hardware(int index, char* out, size_t n) {
    return guard(out, n, [&] {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (index < 0 || NSUInteger(index) >= all.count) throw Unavailable("no Metal device");
        std::snprintf(out, n, "%s\tmacOS %s", all[index].name.UTF8String,
                      NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    });
}

}  // namespace mtl
}  // namespace lbb
