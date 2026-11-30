import Foundation
import llama
import os

/// Captures llama.cpp / ggml log lines (forwarded to os_log, category "llama") so the app can report what
/// llama.cpp actually decided: flash attention on/off, buffer sizes, load mode, ubatch.
enum LlamaLog {
    private static let lock = NSLock()
    private static var partial = ""
    private static var lines: [String] = []
    private static let maxLines = 2000
    private static let logger = Logger(subsystem: "io.github.gavendor98.embedserver", category: "llama")

    private static let installOnce: Void = {
        llama_log_set({ _, text, _ in
            guard let text else { return }
            LlamaLog.append(String(cString: text))
        }, nil)
    }()

    static func install() { _ = installOnce }

    /// Called at the start of each model load so the captured lines describe the current model.
    static func reset() {
        lock.lock()
        lines.removeAll()
        partial = ""
        lock.unlock()
    }

    private static func append(_ s: String) {
        lock.lock()
        defer { lock.unlock() }
        partial += s
        while let nl = partial.firstIndex(of: "\n") {
            let line = String(partial[..<nl])
            partial.removeSubrange(...nl)
            guard !line.trimmingCharacters(in: .whitespaces).isEmpty else { continue }
            lines.append(line)
            logger.debug("\(line, privacy: .public)")
        }
        if lines.count > maxLines { lines.removeFirst(lines.count - maxLines) }
    }

    static func snapshot() -> [String] {
        lock.lock(); defer { lock.unlock() }
        return lines
    }

    /// The lines relevant to memory and performance, for GET /memory.
    static func memoryLines(limit: Int = 120) -> [String] {
        let keys = ["buffer size", "flash attention", "load_mode", "n_ctx", "n_batch", "n_ubatch", "causal", "kv",
                    "mmap", "working set", "residency", "shared buffers", "unified memory", "file size",
                    "model size", "offload", "error", "failed", "warning"]
        let hits = snapshot().filter { line in
            let l = line.lowercased()
            return keys.contains { l.contains($0) }
        }
        return Array(hits.suffix(limit))
    }

    static func flashAttentionStatus() -> String {
        let all = snapshot()
        if all.contains(where: { $0.contains("Flash Attention enabled") }) { return "on" }
        if all.contains(where: { $0.contains("Flash Attention not supported") }) { return "off (not supported)" }
        return "auto (not reported)"
    }

    static func lastError() -> String? {
        snapshot().last { line in
            let l = line.lowercased()
            return l.contains("error") || l.contains("failed")
        }?.trimmingCharacters(in: .whitespaces)
    }
}
