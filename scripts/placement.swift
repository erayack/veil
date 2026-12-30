import CoreML
import Foundation

// Count preferred devices, not actual invocations. Compare with IOReport.
let config = MLModelConfiguration()
config.computeUnits = .cpuAndNeuralEngine
for path in CommandLine.arguments.dropFirst() {
    let source = URL(fileURLWithPath: path)
    guard FileManager.default.fileExists(atPath: source.path) else {
        print("Missing model: \(source.path)")
        exit(1)
    }
    let url = try MLModel.compileModel(at: source)
    defer { try? FileManager.default.removeItem(at: url) }
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
    guard case .program(let p) = plan.modelStructure else { fatalError("Expected ML Program") }
    var counts: [String: Int] = [:]
    for op in p.functions.values.flatMap({ $0.block.operations }) {
        guard let device = plan.deviceUsage(for: op)?.preferred else { continue }
        switch device {
        case .neuralEngine: counts["ANE", default: 0] += 1
        case .cpu: counts["CPU", default: 0] += 1
        case .gpu: counts["GPU", default: 0] += 1
        @unknown default: counts["other", default: 0] += 1
        }
    }
    print(source.lastPathComponent, counts)
}
