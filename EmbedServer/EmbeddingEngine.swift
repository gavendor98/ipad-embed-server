import Foundation
import llama

/// Owns the loaded model and serialises all inference on one queue.
final class EmbeddingEngine: @unchecked Sendable {
    enum State: Equatable {
        case empty
        case loading(String)
        case ready(String)
        case failed(String)

        var text: String {
            switch self {
            case .empty: return "empty"
            case .loading(let what): return "loading \(what)"
            case .ready(let info): return "ready: \(info)"
            case .failed(let why): return "failed: \(why)"
            }
        }
    }

    /// Bytes kept free on top of the GGUF size when checking os_proc_available_memory before a load.
    static let memoryMargin: UInt64 = 1 << 30

    let queue = DispatchQueue(label: "embedserver.inference", qos: .userInitiated)

    private let lock = NSLock()
    private var _state: State = .empty
    private var _modelName = ""
    private var _nEmbd = 0
    private var _nCtx = 0
    private var _loadInfo: [String: Any] = [:]
    private var _wantCPU = false // app is in the background: Metal command buffers would be refused
    private var _backend = LlamaEmbedder.Backend.none
    private var _backendError: String?
    private var _backendSwitches = 0
    private var embedder: LlamaEmbedder? // only touched on `queue`
    private var metalNeedsReset = false // only touched on `queue`

    /// "metal", "cpu", or "none" (no model, or no backend could be created).
    var backend: String {
        lock.lock(); defer { lock.unlock() }
        return _backend.rawValue
    }

    /// Backend details for GET /memory.
    var backendInfo: [String: Any] {
        lock.lock(); defer { lock.unlock() }
        return [
            "backend": _backend.rawValue,
            "requested": _wantCPU ? "cpu" : "metal",
            "error": _backendError.map { $0 as Any } ?? NSNull(),
            "switches": _backendSwitches,
            "cpu_threads": Int(LlamaEmbedder.performanceCores),
        ]
    }

    /// Called on UIApplication.didEnterBackground (true) and willEnterForeground (false). Sets the wanted backend
    /// at once, so every request queued from now on checks it before touching the GPU, and switches on the
    /// inference queue behind any in-flight request (later requests wait for the switch, none is failed).
    /// Completion runs on the inference queue with the resulting backend.
    func setBackground(_ background: Bool, completion: @escaping (String) -> Void) {
        lock.lock()
        _wantCPU = background
        lock.unlock()
        queue.async {
            self.applyBackend()
            completion(self.backend)
        }
    }

    /// Brings the embedder to the wanted backend. Only on `queue`.
    private func applyBackend() {
        guard let e = embedder else {
            publishBackend(.none, error: nil, switched: false)
            return
        }
        lock.lock()
        let target: LlamaEmbedder.Backend = _wantCPU ? .cpu : .metal
        lock.unlock()
        guard e.backend != target || metalNeedsReset else { return }
        let from = e.backend
        do {
            try e.switchBackend(to: target)
        } catch {
            MemoryMonitor.shared.record("backend switch to \(target.rawValue) failed: \(error)")
        }
        metalNeedsReset = false
        MemoryMonitor.shared.record("backend \(from.rawValue) -> \(e.backend.rawValue) (\(target.rawValue) requested)")
        publishBackend(e.backend, error: e.backendError, switched: true)
    }

    private func publishBackend(_ b: LlamaEmbedder.Backend, error: String?, switched: Bool) {
        lock.lock()
        _backend = b
        _backendError = error
        if switched { _backendSwitches += 1 }
        lock.unlock()
    }

    var state: State {
        lock.lock(); defer { lock.unlock() }
        return _state
    }

    var isReady: Bool {
        if case .ready = state { return true }
        return false
    }

    var modelName: String {
        lock.lock(); defer { lock.unlock() }
        return _modelName
    }

    var nEmbd: Int {
        lock.lock(); defer { lock.unlock() }
        return _nEmbd
    }

    var nCtx: Int {
        lock.lock(); defer { lock.unlock() }
        return _nCtx
    }

    /// Parameters and measured memory of the last load attempt, for GET /memory.
    var loadInfo: [String: Any] {
        lock.lock(); defer { lock.unlock() }
        var info = _loadInfo
        info["llama_log"] = LlamaLog.memoryLines()
        return info
    }

    private func setState(_ s: State, name: String? = nil, nEmbd: Int? = nil, nCtx: Int? = nil,
                          loadInfo: [String: Any]? = nil) {
        lock.lock()
        _state = s
        if let name { _modelName = name }
        if let nEmbd { _nEmbd = nEmbd }
        if let nCtx { _nCtx = nCtx }
        if let loadInfo { _loadInfo = loadInfo }
        lock.unlock()
    }

    /// Frees the current model (if any) and loads `url`. Completion runs on the inference queue.
    ///
    /// Before loading, the GGUF size is compared with os_proc_available_memory() minus a 1 GiB margin and
    /// the load is refused if it does not fit (unless `skipMemoryCheck`). The check is conservative on
    /// purpose: XNU leaves clean file-backed pages out of phys_footprint, but it does count "iokit_mapped"
    /// memory, and whether Metal's no-copy wrapping of the mmap'd weights lands there is only known by
    /// measuring (see footprint_delta_bytes in GET /memory). A load that overshoots the limit gets the app
    /// killed, so refusing is the safe default.
    func load(url: URL, config: LlamaEmbedder.Config, skipMemoryCheck: Bool, completion: @escaping (State) -> Void) {
        let name = url.lastPathComponent
        setState(.loading(name), name: name)
        queue.async {
            self.embedder = nil // free the old model before allocating the new one
            self.metalNeedsReset = false
            self.publishBackend(.none, error: nil, switched: false)
            let monitor = MemoryMonitor.shared
            let before = monitor.record("before load \(name)")
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
            let fileBytes = (attrs?[.size] as? NSNumber)?.uint64Value ?? 0
            var info: [String: Any] = [
                "file": name,
                "file_bytes": fileBytes,
                "requested_n_ctx": config.nCtx,
                "requested_n_ubatch": config.nUbatch,
                "load_mode": "mmap",
                "mmap_supported": llama_supports_mmap(),
                "memory_margin_bytes": EmbeddingEngine.memoryMargin,
                "footprint_before_bytes": before.footprintBytes,
                "available_before_bytes": before.availableBytes,
            ]
            if skipMemoryCheck {
                info["memory_check"] = "skipped (setting)"
            } else if before.availableBytes == 0 {
                info["memory_check"] = "not possible (os_proc_available_memory returned 0)"
            } else if fileBytes + EmbeddingEngine.memoryMargin > before.availableBytes {
                let why = EmbedError.insufficientMemory(file: name, fileBytes: fileBytes,
                                                        availableBytes: before.availableBytes).description
                info["memory_check"] = "refused"
                monitor.record("load refused \(name)")
                self.setState(.failed(why), nEmbd: 0, nCtx: 0, loadInfo: info)
                completion(self.state)
                return
            } else {
                info["memory_check"] = "passed"
            }
            let start = Date()
            do {
                let e = try LlamaEmbedder(path: url.path, config: config)
                e.onBatch = { tokens, seqs in
                    monitor.record("after batch: \(tokens) tokens, \(seqs) sequences")
                }
                let after = monitor.record("after load \(name)")
                info["load_seconds"] = Date().timeIntervalSince(start)
                info["n_ctx"] = e.nCtx
                info["n_batch"] = e.nBatch
                info["n_ubatch"] = e.nUbatch
                info["n_seq_max"] = e.nSeqMax
                info["n_embd"] = e.nEmbd
                info["causal_attn"] = e.causalAttn
                info["flash_attn"] = e.flashAttn
                info["description"] = e.description
                info["footprint_after_bytes"] = after.footprintBytes
                info["footprint_delta_bytes"] = Int64(after.footprintBytes) - Int64(before.footprintBytes)
                info["external_after_bytes"] = after.externalBytes
                info["available_after_bytes"] = after.availableBytes
                self.embedder = e
                self.publishBackend(e.backend, error: nil, switched: false)
                self.applyBackend() // loaded while in the background: move to the CPU before any request
                info["backend"] = e.backend.rawValue
                let summary = "\(e.description), n_embd \(e.nEmbd), n_ctx \(e.nCtx), n_ubatch \(e.nUbatch), "
                    + "flash attn \(e.flashAttn), footprint +\(gib(UInt64(max(0, Int64(after.footprintBytes) - Int64(before.footprintBytes)))))"
                self.setState(.ready(summary), nEmbd: e.nEmbd, nCtx: e.nCtx, loadInfo: info)
            } catch {
                monitor.record("load failed \(name)")
                info["error"] = "\(error)"
                self.setState(.failed("\(error)"), nEmbd: 0, nCtx: 0, loadInfo: info)
            }
            completion(self.state)
        }
    }

    func markLoading(_ what: String) {
        setState(.loading(what))
    }

    func markFailed(_ why: String) {
        setState(.failed(why))
    }

    enum Prompt {
        case text(String)
        case tokens([Int32])
    }

    struct Output {
        let embeddings: [[Float]]
        let tokenCounts: [Int]
    }

    /// Tokenises and embeds on the inference queue; completion runs on that queue.
    func embed(_ prompts: [Prompt], completion: @escaping (Result<Output, Error>) -> Void) {
        queue.async {
            guard let e = self.embedder, self.isReady else {
                completion(.failure(EngineUnavailable()))
                return
            }
            self.applyBackend() // the app may have gone to the background since this request was queued
            let tokenised: [[llama_token]] = prompts.map {
                switch $0 {
                case .text(let s): return e.tokenize(s)
                case .tokens(let t): return t.map { llama_token($0) }
                }
            }
            do {
                let vecs: [[Float]]
                do {
                    vecs = try e.embed(tokenised)
                } catch EmbedError.decodeFailed(let code) where e.backend == .metal {
                    // iOS refused the command buffer: the app went to the background while this request ran
                    // (GPU access ends before didEnterBackground is delivered). The Metal backend keeps the
                    // error until its context is recreated, so recreate it either way and retry once; if the
                    // app is in the background by now, applyBackend moves to the CPU instead.
                    MemoryMonitor.shared.record("metal decode failed (\(code)), recreating the context and retrying")
                    self.metalNeedsReset = true
                    self.applyBackend()
                    do {
                        vecs = try e.embed(tokenised)
                    } catch EmbedError.decodeFailed(let again) where e.backend == .metal {
                        // Still refused before the notification arrived: finish this request on the CPU. The next
                        // request (or the lifecycle notification) brings the engine to the wanted backend again.
                        MemoryMonitor.shared.record("metal decode failed again (\(again)), finishing on the CPU")
                        do {
                            try e.switchBackend(to: .cpu)
                        } catch {
                            self.publishBackend(e.backend, error: e.backendError, switched: true)
                            throw error
                        }
                        self.publishBackend(e.backend, error: e.backendError, switched: true)
                        vecs = try e.embed(tokenised)
                    }
                }
                completion(.success(Output(embeddings: vecs, tokenCounts: tokenised.map(\.count))))
            } catch {
                MemoryMonitor.shared.record("batch failed: \(error)")
                completion(.failure(error))
            }
        }
    }
}

struct EngineUnavailable: Error {}
