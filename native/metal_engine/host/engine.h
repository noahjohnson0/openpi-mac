// C interface of the π0.5 Metal engine host.
//
// The host owns a Metal device, a command queue, a kernel library, shared-storage buffers and recorded
// programs. A program is a fixed list of compute dispatches with resolved bindings; running it encodes the
// list into command buffers and waits for the GPU. Callers fill inputs and read outputs through the
// buffers' CPU-visible contents.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PeContext PeContext;

typedef struct PeBinding {
  uint32_t index;   // buffer argument index in the kernel
  int64_t buffer;   // buffer handle
  uint64_t offset;  // byte offset into the buffer
} PeBinding;

typedef struct PeBytes {
  uint32_t index;  // buffer argument index for inline constant data
  uint32_t size;
  const void* data;
} PeBytes;

typedef struct PeRunStats {
  double gpu_ms;     // GPU execution, first command buffer start to last end over both queues
  double wall_ms;    // host time from the first encode to completion
  double encode_ms;  // host time spent encoding
  int32_t command_buffers;
} PeRunStats;

PeContext* pe_create(const char* metallib_path, char* error, size_t error_size);
void pe_destroy(PeContext* ctx);
const char* pe_device_name(PeContext* ctx);
// Bytes the process's Metal device holds in allocations (MTLDevice.currentAllocatedSize). The device is
// shared by every Metal user in the process, so the second form also measures MLX's allocations.
uint64_t pe_device_allocated(PeContext* ctx);
uint64_t pe_default_device_allocated(void);
// MTLDevice supportsFamily: for choosing a kernel path by GPU family (MTLGPUFamily raw value).
int32_t pe_device_supports_family(PeContext* ctx, int64_t family);

int64_t pe_alloc(PeContext* ctx, uint64_t bytes);
void* pe_contents(PeContext* ctx, int64_t buffer);
uint64_t pe_size(PeContext* ctx, int64_t buffer);
void pe_free(PeContext* ctx, int64_t buffer);

// constants: "index:type:value;..." with type b (bool), i (int32), u (uint32) or f (float).
int64_t pe_pipeline(PeContext* ctx, const char* function, const char* constants, char* error, size_t error_size);
uint32_t pe_pipeline_max_threads(PeContext* ctx, int64_t pipeline);

int64_t pe_program(PeContext* ctx);
void pe_program_clear(PeContext* ctx, int64_t program);
int32_t pe_program_size(PeContext* ctx, int64_t program);
// grid counts threadgroups. Returns the command index or -1.
int32_t pe_dispatch(PeContext* ctx, int64_t program, int64_t pipeline, const PeBinding* bindings, int32_t n_bindings,
                    const PeBytes* bytes, int32_t n_bytes, uint32_t threadgroup_memory, const uint32_t grid[3],
                    const uint32_t threadgroup[3]);
// End a command buffer after the first `after` recorded dispatches (after < 0: all recorded so far), so the
// GPU can start on it while the host encodes the rest.
void pe_split(PeContext* ctx, int64_t program, int32_t after);
// Record the next dispatches on command queue `queue` (0 or 1). Queues run independently of each other;
// only pe_signal and pe_wait order them. Recording order must be a valid serial order: partial runs use it.
void pe_set_queue(PeContext* ctx, int64_t program, int32_t queue);
// End a command buffer after the last dispatch recorded on the current queue and signal the returned value
// (or -1 if there is none) when the GPU has finished it.
int64_t pe_signal(PeContext* ctx, int64_t program);
// Start a command buffer on the current queue with the next dispatch, after `value` has been signaled.
void pe_wait(PeContext* ctx, int64_t program, int64_t value);
// Concurrent programs let consecutive dispatches overlap unless a barrier separates them; serial programs
// (the default) order every dispatch after the previous one.
void pe_program_set_concurrent(PeContext* ctx, int64_t program, int32_t concurrent);
// Make the next recorded dispatch wait for all earlier ones (concurrent programs).
void pe_barrier(PeContext* ctx, int64_t program);
// Busy-wait for completion (lower latency, one CPU core busy) instead of sleeping.
void pe_set_poll(PeContext* ctx, int32_t poll);
// Run [first, last) commands of the program `repeat` times back to back (last < 0 means the end). A run of
// part of the program, or with repeat > 1, uses one queue in recording order.
int pe_run(PeContext* ctx, int64_t program, int32_t first, int32_t last, int32_t repeat, PeRunStats* stats,
           char* error, size_t error_size);

#ifdef __cplusplus
}
#endif
