import Foundation
import Darwin
import Metal
import os

/// Process memory as the kernel accounts it.
///
/// Jetsam kills the app when `phys_footprint` reaches the per-process limit. `os_proc_available_memory()`
/// returns that limit minus the current footprint (XNU `memorystatus_available_memory_internal`), so
/// footprint + available is the limit itself. XNU defines phys_footprint as internal (anonymous) + compressed
/// + iokit_mapped + purgeable_nonvolatile + page tables; clean file-backed pages (`external`) are not in it.
struct MemorySnapshot {
    var time = Date()
    var availableBytes: UInt64 = 0      // os_proc_available_memory()
    var footprintBytes: UInt64 = 0      // TASK_VM_INFO phys_footprint
    var footprintPeakBytes: UInt64 = 0  // TASK_VM_INFO ledger_phys_footprint_peak (lifetime of the process)
    var limitRemainingBytes: UInt64 = 0 // TASK_VM_INFO limit_bytes_remaining (same source as available)
    var residentBytes: UInt64 = 0
    var internalBytes: UInt64 = 0       // anonymous memory (heap, Metal private/shared allocations)
    var externalBytes: UInt64 = 0       // resident file-backed pages, e.g. mmap'd model weights
    var compressedBytes: UInt64 = 0
    var virtualBytes: UInt64 = 0
    var taskInfoOK = false

    static let physicalBytes = ProcessInfo.processInfo.physicalMemory

    /// The jetsam limit implied by the two kernel values, 0 if the kernel reports no limit.
    var limitBytes: UInt64 { availableBytes > 0 ? availableBytes + footprintBytes : 0 }

    static func now() -> MemorySnapshot {
        var s = MemorySnapshot()
        s.availableBytes = UInt64(max(0, os_proc_available_memory()))
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        if kr == KERN_SUCCESS {
            s.taskInfoOK = true
            s.footprintBytes = UInt64(info.phys_footprint)
            s.footprintPeakBytes = UInt64(max(0, info.ledger_phys_footprint_peak))
            s.limitRemainingBytes = UInt64(info.limit_bytes_remaining)
            s.residentBytes = UInt64(info.resident_size)
            s.internalBytes = UInt64(info.internal)
            s.externalBytes = UInt64(info.external)
            s.compressedBytes = UInt64(info.compressed)
            s.virtualBytes = UInt64(info.virtual_size)
        }
        return s
    }

    var json: [String: Any] {
        [
            "time": MemorySnapshot.iso.string(from: time),
            "os_proc_available_memory_bytes": availableBytes,
            "phys_footprint_bytes": footprintBytes,
            "phys_footprint_peak_bytes": footprintPeakBytes,
            "limit_bytes": limitBytes,
            "limit_bytes_remaining": limitRemainingBytes,
            "physical_memory_bytes": MemorySnapshot.physicalBytes,
            "resident_bytes": residentBytes,
            "internal_bytes": internalBytes,
            "external_bytes": externalBytes,
            "compressed_bytes": compressedBytes,
            "virtual_bytes": virtualBytes,
            "task_vm_info_ok": taskInfoOK,
        ]
    }

    static let iso: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f
    }()
}

/// Formats bytes as GiB (2^30), the unit used everywhere in the UI.
func gib(_ bytes: UInt64) -> String {
    String(format: "%.2f GiB", Double(bytes) / 1_073_741_824)
}

/// Samples memory, keeps the last events (before/after load, after each batch) and logs them to os_log
/// (subsystem io.github.gavendor98.embedserver, category memory).
final class MemoryMonitor: @unchecked Sendable {
    static let shared = MemoryMonitor()

    struct Event {
        let label: String
        let snapshot: MemorySnapshot
    }

    private static let maxEvents = 64
    private let lock = NSLock()
    private var events: [Event] = []
    private var sampledPeak: UInt64 = 0
    private let logger = Logger(subsystem: "io.github.gavendor98.embedserver", category: "memory")
    let launchTime = Date()

    @discardableResult
    func sample() -> MemorySnapshot {
        let s = MemorySnapshot.now()
        lock.lock()
        sampledPeak = max(sampledPeak, s.footprintBytes)
        lock.unlock()
        return s
    }

    @discardableResult
    func record(_ label: String) -> MemorySnapshot {
        let s = sample()
        lock.lock()
        events.append(Event(label: label, snapshot: s))
        if events.count > MemoryMonitor.maxEvents { events.removeFirst(events.count - MemoryMonitor.maxEvents) }
        lock.unlock()
        logger.notice("\(label, privacy: .public): footprint \(gib(s.footprintBytes), privacy: .public), peak \(gib(s.footprintPeakBytes), privacy: .public), available \(gib(s.availableBytes), privacy: .public), limit \(gib(s.limitBytes), privacy: .public), external \(gib(s.externalBytes), privacy: .public)")
        return s
    }

    /// Peak phys_footprint since launch: the kernel's lifetime ledger peak, or our own samples if larger.
    func peakBytes(_ s: MemorySnapshot) -> UInt64 {
        lock.lock(); defer { lock.unlock() }
        return max(s.footprintPeakBytes, sampledPeak)
    }

    func recentEvents() -> [Event] {
        lock.lock(); defer { lock.unlock() }
        return events
    }
}

/// JSON bodies for GET /health (summary) and GET /memory (full report).
enum MemoryReport {
    /// Also used by EmbeddingEngine's GPU working-set check after each load.
    static let metalDevice = MTLCreateSystemDefaultDevice()

    private static func sysctlInt(_ name: String) -> Any {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return NSNull() }
        return Int(value)
    }

    static func summary() -> [String: Any] {
        let s = MemoryMonitor.shared.sample()
        var out = s.json
        out["phys_footprint_peak_since_launch_bytes"] = MemoryMonitor.shared.peakBytes(s)
        out["entitlements"] = EntitlementReport.current.effective
        return out
    }

    /// "model", "model_state", "backend" and "backend_info" stay the embedder's (v0.2 shape); "reranker" holds the
    /// same four for the reranker, and "models" the per-slot summary (file size, footprint delta, backend).
    static func full(engine: EmbeddingEngine, reranker: EmbeddingEngine) -> [String: Any] {
        let monitor = MemoryMonitor.shared
        let s = monitor.sample()
        let e = engine.loadedBytes, r = reranker.loadedBytes
        var out: [String: Any] = [
            "now": s.json,
            "phys_footprint_peak_since_launch_bytes": monitor.peakBytes(s),
            "physical_memory_bytes": MemorySnapshot.physicalBytes,
            "uptime_seconds": Int(Date().timeIntervalSince(monitor.launchTime)),
            "entitlements": EntitlementReport.current.json,
            "model": engine.loadInfo,
            "model_state": engine.state.text,
            "backend": engine.backend,
            "backend_info": engine.backendInfo,
            "reranker": [
                "model": reranker.loadInfo,
                "model_state": reranker.state.text,
                "backend": reranker.backend,
                "backend_info": reranker.backendInfo,
            ] as [String: Any],
            "models": [
                "embedder": engine.summary,
                "reranker": reranker.summary,
                "total_file_bytes": e.file + r.file,
                "total_footprint_delta_bytes": e.footprintDelta + r.footprintDelta,
            ] as [String: Any],
            "events": monitor.recentEvents().map { e -> [String: Any] in
                var d = e.snapshot.json
                d["event"] = e.label
                return d
            },
        ]
        // XNU sysctls (read-only on release kernels; null if the sandbox refuses): the default per-app limit,
        // the limit granted by increased-memory-limit, and whether app swap is on (then the entitled limit is
        // the full DRAM size, see initialize_entitled_max_task_limit in kern_memorystatus.c).
        out["kernel_sysctl"] = [
            "kern.max_task_pmem_mb": sysctlInt("kern.max_task_pmem"),
            "kern.entitled_max_task_pmem_mb": sysctlInt("kern.entitled_max_task_pmem"),
            "kern.memorystatus_swap_all_apps": sysctlInt("kern.memorystatus_swap_all_apps"),
        ] as [String: Any]
        if let dev = metalDevice {
            out["metal"] = [
                "recommended_max_working_set_bytes": dev.recommendedMaxWorkingSetSize,
                "current_allocated_bytes": UInt64(max(0, dev.currentAllocatedSize)),
                "has_unified_memory": dev.hasUnifiedMemory,
            ] as [String: Any]
        }
        return out
    }
}
