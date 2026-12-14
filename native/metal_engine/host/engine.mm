// Objective-C++ host of the π0.5 Metal engine. See engine.h.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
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
  int32_t queue = 0;
  int64_t wait_before = 0;   // event value to wait for before this command (0: none)
  int64_t signal_after = 0;  // event value to signal after this command (0: none)
};

struct Program {
  std::vector<Command> commands;
  bool concurrent = false;
  bool pending_barrier = false;
  int32_t queue = 0;
  int64_t pending_wait = 0;
  int64_t signals = 0;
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
  id<MTLCommandQueue> queues[2] = {nil, nil};
  id<MTLEvent> event = nil;
  id<MTLSharedEvent> finished = nil;  // polled by the host when `poll` is set
  uint64_t finished_value = 0;
  bool poll = false;
  uint64_t event_base = 0;  // event values below this belong to earlier runs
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
    for (auto& queue : ctx->queues) queue = [ctx->device newCommandQueueWithMaxCommandBufferCount:64];
    ctx->event = [ctx->device newEvent];
    ctx->finished = [ctx->device newSharedEvent];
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

int32_t pe_device_supports_family(PeContext* ctx, int64_t family) {
  return [ctx->device supportsFamily:(MTLGPUFamily)family] ? 1 : 0;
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

void pe_program_clear(PeContext* ctx, int64_t program) {
  const bool concurrent = ctx->programs.at(program).concurrent;
  ctx->programs[program] = Program{};
  ctx->programs[program].concurrent = concurrent;
}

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
  cmd.queue = prog.queue;
  cmd.wait_before = prog.pending_wait;
  prog.pending_wait = 0;
  auto& commands = prog.commands;
  commands.push_back(std::move(cmd));
  return int32_t(commands.size()) - 1;
}

void pe_program_set_concurrent(PeContext* ctx, int64_t program, int32_t concurrent) {
  ctx->programs.at(program).concurrent = concurrent != 0;
}

void pe_barrier(PeContext* ctx, int64_t program) { ctx->programs.at(program).pending_barrier = true; }

void pe_set_queue(PeContext* ctx, int64_t program, int32_t queue) {
  ctx->programs.at(program).queue = queue ? 1 : 0;
}

int64_t pe_signal(PeContext* ctx, int64_t program) {
  auto& prog = ctx->programs.at(program);
  for (auto it = prog.commands.rbegin(); it != prog.commands.rend(); ++it) {
    if (it->queue != prog.queue) continue;
    if (!it->signal_after) it->signal_after = ++prog.signals;
    return it->signal_after;
  }
  return -1;
}

void pe_wait(PeContext* ctx, int64_t program, int64_t value) { ctx->programs.at(program).pending_wait = value; }

void pe_split(PeContext* ctx, int64_t program, int32_t after) {
  auto& commands = ctx->programs.at(program).commands;
  if (after < 0) after = int32_t(commands.size());
  if (after > 0 && size_t(after) <= commands.size()) commands[after - 1].split_after = true;
}

void pe_set_poll(PeContext* ctx, int32_t poll) { ctx->poll = poll != 0; }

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
    // Queues and events apply to whole runs only: part of a program may wait for a signal outside it.
    const bool queued = prog.signals > 0 && first == 0 && size_t(last) == commands.size() && repeat == 1;
    const uint64_t base = ctx->event_base;
    if (queued) ctx->event_base += prog.signals;
    double t0 = now_ms(), encode = 0;
    std::vector<id<MTLCommandBuffer>> submitted;
    id<MTLCommandBuffer> cb[2] = {nil, nil};
    id<MTLComputeCommandEncoder> enc[2] = {nil, nil};
    auto open = [&](int q, int64_t wait) {
      cb[q] = [ctx->queues[q] commandBufferWithUnretainedReferences];
      if (wait) [cb[q] encodeWaitForEvent:ctx->event value:base + wait];
      enc[q] = [cb[q] computeCommandEncoderWithDispatchType:type];
    };
    auto close = [&](int q, int64_t signal, bool final_buffer = false) {
      [enc[q] endEncoding];
      if (signal) [cb[q] encodeSignalEvent:ctx->event value:base + signal];
      if (final_buffer && ctx->poll) [cb[q] encodeSignalEvent:ctx->finished value:++ctx->finished_value];
      [cb[q] commit];
      submitted.push_back(cb[q]);
      cb[q] = nil;
      enc[q] = nil;
    };
    for (int32_t r = 0; r < repeat; ++r) {
      double e0 = now_ms();
      for (int32_t i = first; i < last; ++i) {
        const Command& c = commands[i];
        const int q = queued ? c.queue : 0;
        if (queued && c.wait_before && enc[q]) close(q, 0);
        if (!enc[q]) open(q, queued ? c.wait_before : 0);
        else if (c.barrier_before && prog.concurrent) [enc[q] memoryBarrierWithScope:MTLBarrierScopeBuffers];
        id<MTLComputeCommandEncoder> e = enc[q];
        [e setComputePipelineState:c.pipeline];
        for (const auto& [index, buf] : c.buffers) [e setBuffer:buf.first offset:buf.second atIndex:index];
        for (const auto& [index, data] : c.bytes) [e setBytes:data.data() length:data.size() atIndex:index];
        if (c.threadgroup_memory) [e setThreadgroupMemoryLength:c.threadgroup_memory atIndex:0];
        [e dispatchThreadgroups:c.grid threadsPerThreadgroup:c.threadgroup];
        if (c.split_after || (queued && c.signal_after)) {
          encode += now_ms() - e0;
          close(q, queued ? c.signal_after : 0);
          e0 = now_ms();
        }
      }
      encode += now_ms() - e0;
    }
    for (int q : {0, 1}) {
      if (enc[q]) close(q, 0, !prog.signals);
    }
    if (submitted.empty()) {
      if (stats) *stats = PeRunStats{0, 0, 0, 0};
      return 0;
    }
    if (ctx->poll && !prog.signals) {
      while (ctx->finished.signaledValue < ctx->finished_value && submitted.back().status != MTLCommandBufferStatusError) {
      }
    } else {
      for (auto& b : submitted) [b waitUntilCompleted];
    }
    double t1 = now_ms();
    for (auto& b : submitted) [b waitUntilCompleted];
    for (auto& b : submitted) {
      if (b.status == MTLCommandBufferStatusError) {
        set_error(error, error_size, b.error ? b.error.localizedDescription.UTF8String : "command buffer failed");
        return -1;
      }
    }
    if (stats) {
      double start = submitted.front().GPUStartTime, end = 0;
      for (auto& b : submitted) {
        start = std::min(start, double(b.GPUStartTime));
        end = std::max(end, double(b.GPUEndTime));
      }
      stats->gpu_ms = (end - start) * 1e3;
      stats->wall_ms = t1 - t0;
      stats->encode_ms = encode;
      stats->command_buffers = int32_t(submitted.size());
    }
    return 0;
  }
}

}  // extern "C"
