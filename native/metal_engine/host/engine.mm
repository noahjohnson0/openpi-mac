// Objective-C++ host of the π0.5 Metal engine. See engine.h.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine.h"

namespace {

struct Command {
  id<MTLComputePipelineState> pipeline = nil;
  std::vector<std::pair<uint32_t, std::pair<id<MTLBuffer>, uint64_t>>> buffers;
  std::vector<std::pair<uint32_t, std::vector<uint8_t>>> bytes;
  uint32_t threadgroup_memory = 0;
  MTLSize grid{1, 1, 1};
  MTLSize threadgroup{1, 1, 1};
  bool split_after = false;
  bool barrier_before = false;
};

struct Program {
  std::vector<Command> commands;
  bool concurrent = false;
  bool pending_barrier = false;
};

void set_error(char* error, size_t size, const std::string& message) {
  if (error && size) {
    std::strncpy(error, message.c_str(), size - 1);
    error[size - 1] = 0;
  }
}

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace

struct PeContext {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  std::vector<id<MTLBuffer>> buffers;
  std::vector<id<MTLComputePipelineState>> pipelines;
  std::unordered_map<std::string, int64_t> pipeline_cache;
  std::vector<Program> programs;
  std::string name;
};

extern "C" {

PeContext* pe_create(const char* metallib_path, char* error, size_t error_size) {
  @autoreleasepool {
    auto* ctx = new PeContext();
    ctx->device = MTLCreateSystemDefaultDevice();
    if (!ctx->device) {
      set_error(error, error_size, "no Metal device");
      delete ctx;
      return nullptr;
    }
    ctx->queue = [ctx->device newCommandQueueWithMaxCommandBufferCount:64];
    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
    ctx->library = [ctx->device newLibraryWithURL:url error:&err];
    if (!ctx->library) {
      set_error(error, error_size, err ? err.localizedDescription.UTF8String : "cannot load metallib");
      delete ctx;
      return nullptr;
    }
    ctx->name = ctx->device.name.UTF8String;
    return ctx;
  }
}

void pe_destroy(PeContext* ctx) { delete ctx; }

const char* pe_device_name(PeContext* ctx) { return ctx->name.c_str(); }

uint64_t pe_device_allocated(PeContext* ctx) { return ctx->device.currentAllocatedSize; }

int32_t pe_default_device_supports_family(int32_t family) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device && [device supportsFamily:static_cast<MTLGPUFamily>(family)];
  }
}

uint64_t pe_default_device_allocated(void) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device ? device.currentAllocatedSize : 0;
  }
}

int64_t pe_alloc(PeContext* ctx, uint64_t bytes) {
  id<MTLBuffer> buffer = [ctx->device newBufferWithLength:(bytes ? bytes : 16)
                                                  options:MTLResourceStorageModeShared |
                                                          MTLResourceHazardTrackingModeTracked];
  if (!buffer) return -1;
  ctx->buffers.push_back(buffer);
  return int64_t(ctx->buffers.size()) - 1;
}

void* pe_contents(PeContext* ctx, int64_t buffer) { return ctx->buffers.at(buffer).contents; }

uint64_t pe_size(PeContext* ctx, int64_t buffer) { return ctx->buffers.at(buffer).length; }

void pe_free(PeContext* ctx, int64_t buffer) {
  if (buffer >= 0 && size_t(buffer) < ctx->buffers.size()) ctx->buffers[buffer] = nil;
}

int64_t pe_pipeline(PeContext* ctx, const char* function, const char* constants, char* error, size_t error_size) {
  @autoreleasepool {
    std::string key = std::string(function) + "|" + (constants ? constants : "");
    if (auto it = ctx->pipeline_cache.find(key); it != ctx->pipeline_cache.end()) return it->second;
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    std::string spec = constants ? constants : "";
    size_t start = 0;
    while (start < spec.size()) {
      size_t end = spec.find(';', start);
      if (end == std::string::npos) end = spec.size();
      std::string item = spec.substr(start, end - start);
      start = end + 1;
      if (item.empty()) continue;
      size_t a = item.find(':'), b = item.find(':', a + 1);
      if (a == std::string::npos || b == std::string::npos) {
        set_error(error, error_size, "bad function constant: " + item);
        return -1;
      }
      NSUInteger index = std::stoul(item.substr(0, a));
      char type = item[a + 1];
      std::string value = item.substr(b + 1);
      if (type == 'b') {
        bool v = value == "1" || value == "true";
        [values setConstantValue:&v type:MTLDataTypeBool atIndex:index];
      } else if (type == 'i') {
        int32_t v = std::stoi(value);
        [values setConstantValue:&v type:MTLDataTypeInt atIndex:index];
      } else if (type == 'u') {
        uint32_t v = uint32_t(std::stoul(value));
        [values setConstantValue:&v type:MTLDataTypeUInt atIndex:index];
      } else if (type == 'f') {
        float v = std::stof(value);
        [values setConstantValue:&v type:MTLDataTypeFloat atIndex:index];
      } else {
        set_error(error, error_size, "bad function constant type: " + item);
        return -1;
      }
    }
    NSError* err = nil;
    id<MTLFunction> fn = [ctx->library newFunctionWithName:[NSString stringWithUTF8String:function]
                                            constantValues:values
                                                     error:&err];
    if (!fn) {
      set_error(error, error_size, err ? err.localizedDescription.UTF8String : "function not found");
      return -1;
    }
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithDescriptor:desc
                                                                                 options:MTLPipelineOptionNone
                                                                              reflection:nil
                                                                                   error:&err];
    if (!pso) {
      set_error(error, error_size, err ? err.localizedDescription.UTF8String : "pipeline creation failed");
      return -1;
    }
    ctx->pipelines.push_back(pso);
    int64_t handle = int64_t(ctx->pipelines.size()) - 1;
    ctx->pipeline_cache[key] = handle;
    return handle;
  }
}

uint32_t pe_pipeline_max_threads(PeContext* ctx, int64_t pipeline) {
  return uint32_t(ctx->pipelines.at(pipeline).maxTotalThreadsPerThreadgroup);
}

int64_t pe_program(PeContext* ctx) {
  ctx->programs.emplace_back();
  return int64_t(ctx->programs.size()) - 1;
}

void pe_program_clear(PeContext* ctx, int64_t program) { ctx->programs.at(program).commands.clear(); }

int32_t pe_program_size(PeContext* ctx, int64_t program) {
  return int32_t(ctx->programs.at(program).commands.size());
}

int32_t pe_dispatch(PeContext* ctx, int64_t program, int64_t pipeline, const PeBinding* bindings, int32_t n_bindings,
                    const PeBytes* bytes, int32_t n_bytes, uint32_t threadgroup_memory, const uint32_t grid[3],
                    const uint32_t threadgroup[3]) {
  if (program < 0 || size_t(program) >= ctx->programs.size()) return -1;
  if (pipeline < 0 || size_t(pipeline) >= ctx->pipelines.size()) return -1;
  Command cmd;
  cmd.pipeline = ctx->pipelines[pipeline];
  for (int32_t i = 0; i < n_bindings; ++i) {
    const auto& b = bindings[i];
    if (b.buffer < 0 || size_t(b.buffer) >= ctx->buffers.size() || !ctx->buffers[b.buffer]) return -1;
    cmd.buffers.push_back({b.index, {ctx->buffers[b.buffer], b.offset}});
  }
  for (int32_t i = 0; i < n_bytes; ++i) {
    const auto* p = static_cast<const uint8_t*>(bytes[i].data);
    cmd.bytes.push_back({bytes[i].index, std::vector<uint8_t>(p, p + bytes[i].size)});
  }
  cmd.threadgroup_memory = threadgroup_memory;
  cmd.grid = MTLSizeMake(grid[0], grid[1], grid[2]);
  cmd.threadgroup = MTLSizeMake(threadgroup[0], threadgroup[1], threadgroup[2]);
  auto& prog = ctx->programs[program];
  cmd.barrier_before = prog.pending_barrier;
  prog.pending_barrier = false;
  auto& commands = prog.commands;
  commands.push_back(std::move(cmd));
  return int32_t(commands.size()) - 1;
}

void pe_program_set_concurrent(PeContext* ctx, int64_t program, int32_t concurrent) {
  ctx->programs.at(program).concurrent = concurrent != 0;
}

void pe_barrier(PeContext* ctx, int64_t program) { ctx->programs.at(program).pending_barrier = true; }

void pe_split(PeContext* ctx, int64_t program, int32_t after) {
  auto& commands = ctx->programs.at(program).commands;
  if (after > 0 && size_t(after) <= commands.size()) commands[after - 1].split_after = true;
}

int pe_run(PeContext* ctx, int64_t program, int32_t first, int32_t last, int32_t repeat, PeRunStats* stats,
           char* error, size_t error_size) {
  @autoreleasepool {
    auto& prog = ctx->programs.at(program);
    auto& commands = prog.commands;
    const MTLDispatchType type = prog.concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
    if (last < 0 || size_t(last) > commands.size()) last = int32_t(commands.size());
    if (first < 0 || first > last) {
      set_error(error, error_size, "bad command range");
      return -1;
    }
    double t0 = now_ms(), encode = 0;
    std::vector<id<MTLCommandBuffer>> submitted;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    auto open = [&] {
      cb = [ctx->queue commandBufferWithUnretainedReferences];
      enc = [cb computeCommandEncoderWithDispatchType:type];
    };
    auto close = [&] {
      [enc endEncoding];
      [cb commit];
      submitted.push_back(cb);
      cb = nil;
      enc = nil;
    };
    for (int32_t r = 0; r < repeat; ++r) {
      double e0 = now_ms();
      for (int32_t i = first; i < last; ++i) {
        const Command& c = commands[i];
        if (!enc) open();
        else if (c.barrier_before && prog.concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:c.pipeline];
        for (const auto& [index, buf] : c.buffers) [enc setBuffer:buf.first offset:buf.second atIndex:index];
        for (const auto& [index, data] : c.bytes) [enc setBytes:data.data() length:data.size() atIndex:index];
        if (c.threadgroup_memory) [enc setThreadgroupMemoryLength:c.threadgroup_memory atIndex:0];
        [enc dispatchThreadgroups:c.grid threadsPerThreadgroup:c.threadgroup];
        if (c.split_after) {
          encode += now_ms() - e0;
          close();
          e0 = now_ms();
        }
      }
      encode += now_ms() - e0;
    }
    if (enc) close();
    if (submitted.empty()) {
      if (stats) *stats = PeRunStats{0, 0, 0, 0};
      return 0;
    }
    [submitted.back() waitUntilCompleted];
    double t1 = now_ms();
    for (auto& b : submitted) {
      if (b.status == MTLCommandBufferStatusError) {
        set_error(error, error_size, b.error ? b.error.localizedDescription.UTF8String : "command buffer failed");
        return -1;
      }
    }
    if (stats) {
      // Wait for every buffer's timestamps (completion of the last implies the rest finished).
      for (auto& b : submitted) [b waitUntilCompleted];
      stats->gpu_ms = (submitted.back().GPUEndTime - submitted.front().GPUStartTime) * 1e3;
      stats->wall_ms = t1 - t0;
      stats->encode_ms = encode;
      stats->command_buffers = int32_t(submitted.size());
    }
    return 0;
  }
}

}  // extern "C"
