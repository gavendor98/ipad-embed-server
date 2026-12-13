import Foundation
import Metal
import llama

/// Owns one model slot (the embedder or the reranker) and serialises its inference on its own queue, so a
/// rerank request does not wait for an embedding batch and vice versa (both share the GPU).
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

    /// Held by a slot from its memory check until its load finishes, so the two slots never check and load at
    /// the same time (each check must see the other model fully loaded or not at all).
    private static let loadLock = NSLock()

    let kind: ModelKind
    let queue: DispatchQueue
    /// The other slot, for the combined memory check.
    weak var peer: EmbeddingEngine?

    private let lock = NSLock()
    private var _state: State = .empty
    private var _modelName = ""
    private var _nEmbd = 0
    private var _nCtx = 0
    private var _loadInfo: [String: Any] = [:]
    private var _fileBytes: UInt64 = 0 // GGUF size of the loaded model, 0 if none
    private var _footprintDelta: Int64 = 0 // phys_footprint added by loading it
    private var _wantCPU = false // app is in the background: Metal command buffers would be refused
    private var _backend = LlamaEmbedder.Backend.none
    private var _backendError: String?
    private var _backendSwitches = 0
    private var embedder: LlamaEmbedder? // only touched on `queue`
    private var metalNeedsReset = false // only touched on `queue`
    /// The GPU working set was full after the last switch to Metal, so this slot stays on the CPU until the next
    /// foreground transition or load re-checks it (otherwise every request would switch back and forth).
    /// Only touched on `queue`.
    private var metalBlocked = false

    init(kind: ModelKind) {
        self.kind = kind
        queue = DispatchQueue(label: "embedserver.inference.\(kind.label)", qos: .userInitiated)
    }

    /// The loaded model's GGUF size and the phys_footprint its load added (both 0 when nothing is loaded).
    var loadedBytes: (file: UInt64, footprintDelta: Int64) {
        lock.lock(); defer { lock.unlock() }
        return (_fileBytes, _footprintDelta)
    }

    /// One slot for GET /health and /memory: model, state, backend and memory numbers.
    var summary: [String: Any] {
        let loaded = loadedBytes
        return [
            "model": modelName,
            "model_state": state.text,
            "ready": isReady,
            "pooling": kind.rawValue,
            "backend": backend,
            "file_bytes": loaded.file,
            "footprint_delta_bytes": loaded.footprintDelta,
        ]
    }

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
            if !background { self.metalBlocked = false } // the other slot may have freed GPU memory: re-check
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
        var target: LlamaEmbedder.Backend = _wantCPU ? .cpu : .metal
        lock.unlock()
        if target == .metal && metalBlocked && !metalNeedsReset { target = .cpu }
        guard e.backend != target || metalNeedsReset else { return }
        let from = e.backend
        do {
            try e.switchBackend(to: target)
        } catch {
            MemoryMonitor.shared.record("backend switch to \(target.rawValue) failed: \(error)")
        }
        metalNeedsReset = false
        var backendErr = e.backendError
        if e.backend == .metal, let dev = MemoryReport.metalDevice {
            // The working-set check at load cannot see buffers allocated later (a load in the background, the
            // other slot's context recreated on Metal): past it the next command buffer fails with zeroed outputs.
            let allocated = UInt64(max(0, dev.currentAllocatedSize))
            let limit = dev.recommendedMaxWorkingSetSize
            if allocated > limit {
                MemoryMonitor.shared.record("\(kind.label): GPU working set full (\(gib(allocated)) of \(gib(limit))), "
                    + "staying on the CPU")
                metalBlocked = true
                do {
                    try e.switchBackend(to: .cpu)
                } catch {
                    MemoryMonitor.shared.record("backend switch to cpu failed: \(error)")
                }
                backendErr = e.backend == .cpu
                    ? "GPU working set full (\(gib(allocated)) allocated of \(gib(limit))): staying on CPU"
                    : e.backendError
            }
        }
        MemoryMonitor.shared.record("backend \(from.rawValue) -> \(e.backend.rawValue) (\(target.rawValue) requested)")
        publishBackend(e.backend, error: backendErr, switched: true)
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

    /// Parameters and measured memory of the last load attempt, for GET /memory. `llama_log` holds llama.cpp's
    /// memory-related log lines from this slot's load.
    var loadInfo: [String: Any] {
        lock.lock(); defer { lock.unlock() }
        return _loadInfo
    }

    private func setState(_ s: State, name: String? = nil, nEmbd: Int? = nil, nCtx: Int? = nil,
                          loadInfo: [String: Any]? = nil, loaded: (UInt64, Int64)? = nil) {
        lock.lock()
        _state = s
        if let name { _modelName = name }
        if let nEmbd { _nEmbd = nEmbd }
        if let nCtx { _nCtx = nCtx }
        if let loadInfo { _loadInfo = loadInfo }
        if let loaded {
            _fileBytes = loaded.0
            _footprintDelta = loaded.1
        }
        lock.unlock()
    }

    /// Frees the model (if any) and empties the slot. Completion runs on the inference queue.
    func unload(completion: @escaping () -> Void) {
        queue.async {
            self.embedder = nil
            self.metalNeedsReset = false
            self.metalBlocked = false
            self.publishBackend(.none, error: nil, switched: false)
            MemoryMonitor.shared.record("unloaded \(self.kind.label)")
            self.setState(.empty, name: "", nEmbd: 0, nCtx: 0, loadInfo: [:], loaded: (0, 0))
            completion()
        }
    }

    /// Frees the current model (if any) and loads `url`. Completion runs on the inference queue.
    ///
    /// Before loading, the GGUF size is compared with os_proc_available_memory() minus a 1 GiB margin and
    /// the load is refused if it does not fit (unless `skipMemoryCheck`). The check is conservative on
    /// purpose: XNU leaves clean file-backed pages out of phys_footprint, but it does count "iokit_mapped"
    /// memory, and whether Metal's no-copy wrapping of the mmap'd weights lands there is only known by
    /// measuring (see footprint_delta_bytes in GET /memory). A load that overshoots the limit gets the app
    /// killed, so refusing is the safe default.
    ///
    /// With the other slot loaded the check covers both models: new file + other file + margin must fit in
    /// available + the footprint the other model's load added. If the weights are counted in phys_footprint
    /// (delta about the file size) that is the single-file check again, since available already excludes the
    /// other model; if they are not counted, both files must fit in what is left.
    func load(url: URL, config: LlamaEmbedder.Config, skipMemoryCheck: Bool, completion: @escaping (State) -> Void) {
        let name = url.lastPathComponent
        setState(.loading(name), name: name)
        queue.async {
            EmbeddingEngine.loadLock.lock()
            defer { EmbeddingEngine.loadLock.unlock() }
            self.embedder = nil // free the old model before allocating the new one
            self.metalNeedsReset = false
            self.metalBlocked = false
            self.publishBackend(.none, error: nil, switched: false)
            self.setState(.loading(name), loaded: (0, 0))
            let monitor = MemoryMonitor.shared
            let before = monitor.record("before load \(self.kind.label) \(name)")
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
            let fileBytes = (attrs?[.size] as? NSNumber)?.uint64Value ?? 0
            let other = self.peer?.loadedBytes ?? (file: 0, footprintDelta: 0)
            let otherName = self.peer?.modelName ?? ""
            let budget = before.availableBytes + UInt64(max(0, other.footprintDelta))
            var info: [String: Any] = [
                "slot": self.kind.label,
                "file": name,
                "file_bytes": fileBytes,
                "other_model_file_bytes": other.file,
                "other_model_footprint_delta_bytes": other.footprintDelta,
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
            } else if fileBytes + other.file + EmbeddingEngine.memoryMargin > budget {
                let why = other.file > 0
                    ? EmbedError.insufficientMemoryTogether(file: name, fileBytes: fileBytes, other: otherName,
                                                            otherBytes: other.file, budgetBytes: budget).description
                    : EmbedError.insufficientMemory(file: name, fileBytes: fileBytes,
                                                    availableBytes: before.availableBytes).description
                info["memory_check"] = "refused"
                monitor.record("load refused \(name)")
                self.setState(.failed(why), nEmbd: 0, nCtx: 0, loadInfo: info)
                completion(self.state)
                return
            } else {
                info["memory_check"] = other.file > 0 ? "passed (both models)" : "passed"
            }
            let start = Date()
            do {
                let e = try LlamaEmbedder(path: url.path, config: config, kind: self.kind)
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
                info["pooling"] = self.kind.rawValue
                if self.kind == .rerank {
                    info["n_cls_out"] = e.nClsOut
                    info["rerank_template"] = e.rerankTemplate.map { $0 as Any } ?? NSNull()
                }
                let delta = Int64(after.footprintBytes) - Int64(before.footprintBytes)
                info["footprint_after_bytes"] = after.footprintBytes
                info["footprint_delta_bytes"] = delta
                info["external_after_bytes"] = after.externalBytes
                info["available_after_bytes"] = after.availableBytes
                info["llama_log"] = LlamaLog.memoryLines()
                self.lock.lock()
                let inBackground = self._wantCPU
                self.lock.unlock()
                if inBackground {
                    // Loaded in the background: applyBackend moves it to the CPU below, and the working set is
                    // checked when it switches to Metal in the foreground.
                    info["memory_check"] = "\(info["memory_check"] as? String ?? "passed"); GPU check deferred (background)"
                } else if let dev = MemoryReport.metalDevice {
                    // Both slots' Metal buffers (no-copy weights, KV, compute) count here. Past the working set,
                    // ggml-metal's command buffers fail; the first failure still returns success with zeroed
                    // outputs (the error only surfaces on the next decode), so refuse instead of serving garbage.
                    let allocated = UInt64(max(0, dev.currentAllocatedSize))
                    let limit = dev.recommendedMaxWorkingSetSize
                    info["metal_allocated_after_bytes"] = allocated
                    info["metal_working_set_bytes"] = limit
                    if allocated > limit && !skipMemoryCheck {
                        info["memory_check"] = "refused (GPU working set)"
                        throw EmbedError.gpuWorkingSet(file: name, allocatedBytes: allocated, limitBytes: limit)
                    }
                }
                self.embedder = e
                self.publishBackend(e.backend, error: nil, switched: false)
                self.applyBackend() // loaded while in the background: move to the CPU before any request
                info["backend"] = e.backend.rawValue
                if self.kind == .rerank, let why = self.rerankSelfTest(e, info: &info) {
                    // A GGUF whose rank head gives flat or wrong scores would silently disable reranking for
                    // every client, so the slot is failed (visible in /health models.reranker.model_state).
                    monitor.record("self-test failed \(name)")
                    self.embedder = nil
                    self.publishBackend(.none, error: nil, switched: false)
                    info["error"] = why
                    self.setState(.failed(why), nEmbd: 0, nCtx: 0, loadInfo: info)
                    completion(self.state)
                    return
                }
                let size = self.kind == .rerank ? "n_cls_out \(e.nClsOut)" : "n_embd \(e.nEmbd)"
                let summary = "\(e.description), \(size), n_ctx \(e.nCtx), n_ubatch \(e.nUbatch), "
                    + "flash attn \(e.flashAttn), footprint +\(gib(UInt64(max(0, delta))))"
                self.setState(.ready(summary), nEmbd: e.nEmbd, nCtx: e.nCtx, loadInfo: info,
                              loaded: (fileBytes, delta))
            } catch {
                monitor.record("load failed \(name)")
                info["error"] = "\(error)"
                info["llama_log"] = LlamaLog.memoryLines()
                self.setState(.failed("\(error)"), nEmbd: 0, nCtx: 0, loadInfo: info)
            }
            completion(self.state)
        }
    }

    /// Fixed reranker self-test, scored after every reranker load: document 0 answers the query, the others
    /// do not, so a working reranker must score it clearly highest.
    static let selfTestQuery = "Where did Vaelen hide the iron seal?"
    static let selfTestDocuments = [
        "Vaelen buried the iron seal under the chapel altar.",
        "Orin is owed 50 gold.",
        "The weather turned cold in the mountains.",
    ]
    /// How far document 0 must score above every other document (scores of a Qwen3 reranker are P("yes")).
    static let selfTestMargin: Float = 0.1

    /// nil if `scores` (one per selfTestDocuments entry) pass the self-test, else why not.
    static func selfTestFailure(_ scores: [Float]) -> String? {
        guard scores.count == selfTestDocuments.count, scores.allSatisfy({ $0.isFinite }) else {
            return "missing or non-finite scores"
        }
        if Set(scores).count == 1 { return "all documents got the same score" }
        let best = scores[1...].max() ?? -Float.infinity
        if scores[0] - best < selfTestMargin {
            return "the relevant document 0 is not at least \(selfTestMargin) above the others"
        }
        return nil
    }

    /// Scores the fixed self-test example with the freshly loaded reranker. Records the scores in `info`
    /// ("self_test", "self_test_scores"); returns nil if it passed, else the failure message. Only on `queue`.
    private func rerankSelfTest(_ e: LlamaEmbedder, info: inout [String: Any]) -> String? {
        let prompts = EmbeddingEngine.selfTestDocuments.map {
            e.rerankPrompt(query: EmbeddingEngine.selfTestQuery, document: $0)
        }
        let failure: String
        do {
            let scores = try withMetalRecovery(e, isGarbage: EmbeddingEngine.garbageScores(prompts)) {
                try e.rank(prompts)
            }
            info["self_test_scores"] = scores.map { $0.isFinite ? Double($0) as Any : NSNull() as Any } // JSON has no NaN
            guard let why = EmbeddingEngine.selfTestFailure(scores) else {
                info["self_test"] = "passed"
                return nil
            }
            let shown = scores.map { String(format: "%.4f", $0) }.joined(separator: ", ")
            failure = "\(why) (scores [\(shown)])"
        } catch {
            failure = "could not score: \(error)"
        }
        info["self_test"] = "failed: \(failure)"
        return "reranker self-test failed: \(failure) for the query \"\(EmbeddingEngine.selfTestQuery)\". "
            + "This GGUF's rank head gives meaningless scores; use the default reranker URL (README: Reranker)."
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

    struct RerankOutput {
        let scores: [Float] // one per document, in input order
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
                let vecs = try self.withMetalRecovery(e, isGarbage: EmbeddingEngine.garbageVectors) {
                    try e.embed(tokenised)
                }
                if vecs.contains(where: { !$0.allSatisfy(\.isFinite) }) {
                    throw EmbedError.decodeFailed(EmbeddingEngine.garbageCode) // JSON cannot encode NaN
                }
                completion(.success(Output(embeddings: vecs, tokenCounts: tokenised.map(\.count))))
            } catch {
                MemoryMonitor.shared.record("batch failed: \(error)")
                completion(.failure(error))
            }
        }
    }

    /// Scores every (query, document) pair like llama-server --reranking (one prompt per document from the
    /// GGUF's rerank template); completion runs on the inference queue.
    func rerank(query: String, documents: [String], completion: @escaping (Result<RerankOutput, Error>) -> Void) {
        queue.async {
            guard let e = self.embedder, e.kind == .rerank, self.isReady else {
                completion(.failure(EngineUnavailable()))
                return
            }
            self.applyBackend()
            let prompts = documents.map { e.rerankPrompt(query: query, document: $0) }
            do {
                let scores = try self.withMetalRecovery(e, isGarbage: EmbeddingEngine.garbageScores(prompts)) {
                    try e.rank(prompts)
                }
                if !scores.allSatisfy(\.isFinite) {
                    throw EmbedError.decodeFailed(EmbeddingEngine.garbageCode) // JSON cannot encode NaN
                }
                completion(.success(RerankOutput(scores: scores, tokenCounts: prompts.map(\.count))))
            } catch {
                MemoryMonitor.shared.record("rerank batch failed: \(error)")
                completion(.failure(error))
            }
        }
    }

    /// decodeFailed code used when a decode "succeeded" with unusable output (zeroed or non-finite).
    static let garbageCode: Int32 = -1000

    /// Zeroed or non-finite vectors: what ggml-metal returns for the first refused command buffer.
    static func garbageVectors(_ vecs: [[Float]]) -> Bool {
        vecs.contains { v in v.allSatisfy { $0 == 0 } || !v.allSatisfy(\.isFinite) }
    }

    /// Non-finite scores, or every distinct prompt scored the same (zeroed outputs give 0.5 for every document).
    static func garbageScores(_ prompts: [[llama_token]]) -> ([Float]) -> Bool {
        let distinct = Set(prompts).count > 1
        return { scores in
            !scores.allSatisfy(\.isFinite) || (distinct && scores.count > 1 && Set(scores).count == 1)
        }
    }

    /// Runs `work`; if Metal refuses the command buffer, or returns output `isGarbage` rejects (ggml-metal returns
    /// zeroed outputs for the first refused buffer), recreates the context and retries, finishing on the CPU if
    /// Metal still fails. Only on `queue`.
    private func withMetalRecovery<T>(_ e: LlamaEmbedder, isGarbage: (T) -> Bool = { _ in false },
                                      _ body: () throws -> T) throws -> T {
        func work() throws -> T {
            let result = try body()
            if e.backend == .metal && isGarbage(result) {
                throw EmbedError.decodeFailed(EmbeddingEngine.garbageCode)
            }
            return result
        }
        do {
            return try work()
        } catch EmbedError.decodeFailed(let code) where e.backend == .metal {
            // iOS refused the command buffer: the app went to the background while this request ran
            // (GPU access ends before didEnterBackground is delivered). The Metal backend keeps the
            // error until its context is recreated, so recreate it either way and retry once; if the
            // app is in the background by now, applyBackend moves to the CPU instead.
            MemoryMonitor.shared.record("\(kind.label): metal decode failed (\(code)), recreating the context and retrying")
            metalNeedsReset = true
            applyBackend()
            do {
                return try work()
            } catch EmbedError.decodeFailed(let again) where e.backend == .metal {
                // Still refused before the notification arrived: finish this request on the CPU. The next
                // request (or the lifecycle notification) brings the engine to the wanted backend again.
                MemoryMonitor.shared.record("\(kind.label): metal decode failed again (\(again)), finishing on the CPU")
                do {
                    try e.switchBackend(to: .cpu)
                } catch {
                    publishBackend(e.backend, error: e.backendError, switched: true)
                    throw error
                }
                publishBackend(e.backend, error: e.backendError, switched: true)
                return try work()
            }
        }
    }
}

struct EngineUnavailable: Error {}
