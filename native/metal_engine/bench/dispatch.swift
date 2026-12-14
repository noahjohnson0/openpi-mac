// Host dispatch cost in Swift: encode N dependent pe_scale dispatches into one command buffer and wait.
// Usage: dispatch <metallib> <dispatches> <elements> <runs>. Prints one JSON line of medians.
import Foundation
import Metal

let args = CommandLine.arguments
let n = Int(args[2])!, elements = Int(args[3])!, runs = Int(args[4])!
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let library = try! device.makeLibrary(URL: URL(fileURLWithPath: args[1]))
let pso = try! device.makeComputePipelineState(function: library.makeFunction(name: "pe_scale")!)
let a = device.makeBuffer(length: elements * 2, options: .storageModeShared)!
let b = device.makeBuffer(length: elements * 2, options: .storageModeShared)!
var scale: Float = 1.0
var count = UInt32(elements)
let groups = MTLSize(width: (elements + 255) / 256, height: 1, depth: 1)
let threads = MTLSize(width: 256, height: 1, depth: 1)

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

var encode: [Double] = [], wall: [Double] = [], gpu: [Double] = []
for run in 0..<(runs + 5) {
    let t0 = now()
    let cb = queue.makeCommandBufferWithUnretainedReferences()!
    let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
    for i in 0..<n {
        enc.setComputePipelineState(pso)
        enc.setBuffer(i % 2 == 0 ? a : b, offset: 0, index: 0)
        enc.setBuffer(i % 2 == 0 ? b : a, offset: 0, index: 1)
        enc.setBytes(&scale, length: 4, index: 2)
        enc.setBytes(&count, length: 4, index: 3)
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
    }
    enc.endEncoding()
    let t1 = now()
    cb.commit()
    cb.waitUntilCompleted()
    let t2 = now()
    if run >= 5 {
        encode.append(t1 - t0)
        wall.append(t2 - t0)
        gpu.append((cb.gpuEndTime - cb.gpuStartTime) * 1e3)
    }
}
func median(_ x: [Double]) -> Double { let s = x.sorted(); return s[s.count / 2] }
print("{\"host\": \"swift\", \"dispatches\": \(n), \"elements\": \(elements), \"runs\": \(runs), " +
      "\"encode_ms\": \(median(encode)), \"wall_ms\": \(median(wall)), \"gpu_ms\": \(median(gpu))}")
