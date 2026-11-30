import Foundation
import llama

enum EmbedError: Error, CustomStringConvertible {
    case modelLoadFailed(String)
    case contextFailed
    case batchFailed
    case emptyInput
    case tooLarge(tokens: Int, limit: Int)
    case decodeFailed(Int32)
    case noEmbedding
    case insufficientMemory(file: String, fileBytes: UInt64, availableBytes: UInt64)
    case backendUnavailable(String)

    var description: String {
        switch self {
        case .backendUnavailable(let why):
            return "no inference backend: \(why). iOS forbids Metal (GPU) work while the app is in the background "
                + "or the iPad is locked, and the CPU fallback could not be created. Bring the app to the foreground "
                + "(README: Always-on behaviour)."
        case .insufficientMemory(let file, let size, let available):
            return "refused to load \(file): the file is \(gib(size)) but only \(gib(available)) is available to this app "
                + "(os_proc_available_memory) and 1 GiB is kept as margin. Install a build whose increased-memory-limit "
                + "entitlement is active (README: Getting more RAM; check GET /memory), use a smaller quant, or turn on "
                + "'Skip memory check' in Settings if /memory shows the weights are not counted in phys_footprint."
        case .modelLoadFailed(let p): return "failed to load model: \(p)"
        case .contextFailed: return "failed to create llama context"
        case .batchFailed: return "failed to allocate batch"
        case .emptyInput: return "Input content cannot be empty"
        case .tooLarge(let n, let limit):
            return "input is too large to process: \(n) tokens, context size is \(limit)"
        case .decodeFailed(let code): return "llama_process failed with code \(code)"
        case .noEmbedding: return "failed to get embeddings"
        }
    }

    /// True when the client sent something we refuse (HTTP 400), false for server faults (HTTP 500).
    var isClientError: Bool {
        switch self {
        case .emptyInput, .tooLarge: return true
        default: return false
        }
    }

    /// 400 for client errors, 503 when no backend can run (retry later / foreground the app), else 500.
    var httpStatus: Int {
        if isClientError { return 400 }
        if case .backendUnavailable = self { return 503 }
        return 500
    }
}

/// Thin wrapper around llama.cpp that reproduces
/// `llama-server --embedding --pooling last` (euclidean normalisation, embd_normalize = 2).
/// Not thread safe: every call must happen on EmbeddingEngine's serial queue.
///
/// Memory layout (llama.cpp b12864, checked against its source):
///  - weights: load_mode MMAP maps the GGUF read-only with MAP_SHARED and Metal wraps the mapping with
///    newBufferWithBytesNoCopy, so weights are file-backed pages, never copied into the heap;
///  - KV cache: n_ctx cells shared by all sequences (kv_unified), about 144 MiB per 1024 tokens for
///    Qwen3-Embedding-4B/8B (36 layers x 8 KV heads x 128 dims x K+V x f16);
///  - compute buffer: grows with n_ubatch (activations) and, without flash attention, with n_ubatch x n_ctx.
///
/// Backends: iOS refuses Metal command buffers from a background app (locked iPad, other app in front):
/// the command buffer ends with MTLCommandBufferStatusError (BackgroundExecutionNotPermitted), ggml-metal returns
/// GGML_STATUS_FAILED, llama_process returns -3, and the Metal backend then stays in its error state (has_error)
/// until the context is recreated. So in the background EmbeddingEngine switches to a CPU context: a second
/// llama_model over the same GGUF with no GPU devices (mmap'd read-only, so it shares the file's page-cache pages
/// with the Metal model; no weight repacking, so nothing is copied into the heap) and a context with op_offload off
/// and one thread per performance core. Back in the foreground a fresh Metal context replaces it.
final class LlamaEmbedder {
    enum Backend: String {
        case metal, cpu, none
    }
    struct Config: Equatable {
        var nCtx: UInt32 = 1024
        var nUbatch: UInt32 = 512

        static let ctxRange: ClosedRange<UInt32> = 64...32768
        static let ubatchRange: ClosedRange<UInt32> = 32...8192
    }

    static let maxSequences: UInt32 = 8

    private static let backendOnce: Void = { llama_backend_init() }()

    /// Performance cores (hw.perflevel0.physicalcpu), or all active cores if the sysctl is missing.
    static let performanceCores: Int32 = {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        if sysctlbyname("hw.perflevel0.physicalcpu", &value, &size, nil, 0) == 0, value > 0 { return value }
        return Int32(max(1, ProcessInfo.processInfo.activeProcessorCount))
    }()

    private let path: String
    private let model: OpaquePointer // Metal model (all layers offloaded), kept for the whole lifetime
    private var cpuModel: OpaquePointer? // same GGUF without GPU devices, only while on the CPU backend
    private var ctx: OpaquePointer? // nil only when no backend could be created
    private var batch: OpaquePointer?
    private let vocab: OpaquePointer
    private let baseParams: llama_context_params
    private(set) var backend: Backend = .metal
    /// Why the last backend switch did not reach the requested backend (nil when it did).
    private(set) var backendError: String?
    /// Called after every llama_process with (tokens, sequences) in that batch.
    var onBatch: ((Int, Int) -> Void)?

    let nEmbd: Int
    let nCtx: Int
    let nBatch: Int
    let nUbatch: Int
    let nSeqMax: Int
    let causalAttn: Bool
    let flashAttn: String
    let description: String

    init(path: String, config: Config) throws {
        LlamaLog.install()
        LlamaLog.reset()
        _ = LlamaEmbedder.backendOnce

        var mp = llama_model_default_params()
        mp.n_gpu_layers = -1 // negative = offload all layers to Metal
        mp.load_mode = LLAMA_LOAD_MODE_MMAP // never copy weights into the heap

        guard let model = llama_model_load_from_file(path, mp) else {
            let why = LlamaLog.lastError().map { ": \($0)" } ?? ""
            throw EmbedError.modelLoadFailed((path as NSString).lastPathComponent + why)
        }

        let nCtx = min(max(config.nCtx, Config.ctxRange.lowerBound), Config.ctxRange.upperBound)
        var cp = llama_context_default_params()
        cp.n_ctx = nCtx
        cp.n_batch = nCtx // causal models clamp n_batch to n_ctx anyway
        // Causal models (Qwen3-Embedding: the GGUF has no attention.causal key, so llama.cpp uses causal
        // attention) may split one sequence across ubatches; only non-causal ones need n_ubatch >= tokens.
        cp.n_ubatch = min(max(config.nUbatch, Config.ubatchRange.lowerBound), nCtx)
        cp.n_seq_max = LlamaEmbedder.maxSequences
        cp.kv_unified = true // every sequence may use the full context
        cp.embeddings = true
        cp.pooling_type = LLAMA_POOLING_TYPE_LAST
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO // llama.cpp probes the Metal kernel and falls back
        cp.n_threads = LlamaEmbedder.performanceCores // only used by ops on the CPU backend
        cp.n_threads_batch = LlamaEmbedder.performanceCores

        guard let vocab = llama_model_get_vocab(model) else {
            llama_model_free(model)
            throw EmbedError.modelLoadFailed("no vocab")
        }
        let made: (OpaquePointer, OpaquePointer)
        do {
            made = try LlamaEmbedder.makeContext(model, cp)
        } catch {
            llama_model_free(model)
            throw error
        }
        let ctx = made.0
        let batch = made.1

        self.path = path
        self.model = model
        self.ctx = ctx
        self.vocab = vocab
        self.batch = batch
        self.baseParams = cp
        self.nEmbd = Int(llama_model_n_embd_out(model))
        self.nCtx = Int(llama_n_ctx(ctx))
        self.nBatch = Int(llama_n_batch(ctx))
        self.nUbatch = Int(llama_n_ubatch(ctx))
        self.nSeqMax = Int(llama_n_seq_max(ctx))
        self.causalAttn = llama_get_causal_attn(ctx)
        self.flashAttn = LlamaLog.flashAttentionStatus()

        var buf = [CChar](repeating: 0, count: 256)
        _ = llama_model_desc(model, &buf, buf.count)
        self.description = String(cString: buf)
    }

    deinit {
        freeContext()
        if let cpuModel { llama_model_free(cpuModel) }
        llama_model_free(model)
    }

    /// Creates a context (widening n_ubatch for non-causal models) and its batch.
    private static func makeContext(_ model: OpaquePointer, _ params: llama_context_params) throws
        -> (OpaquePointer, OpaquePointer) {
        var cp = params
        guard var ctx = llama_init_from_model(model, cp) else { throw EmbedError.contextFailed }
        if !llama_get_causal_attn(ctx) && llama_n_ubatch(ctx) < llama_n_batch(ctx) {
            // Non-causal (BERT-style) model: the whole sequence must fit in one ubatch.
            llama_free(ctx)
            cp.n_ubatch = cp.n_batch
            guard let wide = llama_init_from_model(model, cp) else { throw EmbedError.contextFailed }
            ctx = wide
        }
        guard let batch = llama_batch_ext_init(ctx) else {
            llama_free(ctx)
            throw EmbedError.batchFailed
        }
        return (ctx, batch)
    }

    private func freeContext() {
        if let batch { llama_batch_ext_free(batch) }
        if let ctx { llama_free(ctx) }
        batch = nil
        ctx = nil
    }

    private func lastLlamaError() -> String {
        LlamaLog.lastError().map { ": \($0)" } ?? ""
    }

    /// Model over the same GGUF with no GPU devices: an empty (NULL-terminated) device list keeps llama.cpp from
    /// adding Metal, so every buffer and op is on the CPU. load_mode MMAP + no extra buffer types (repacking)
    /// keeps the weights as read-only file pages shared with the Metal model's mapping.
    private func loadCPUModel() throws -> OpaquePointer {
        if let cpuModel { return cpuModel }
        var noDevices: [OpaquePointer?] = [nil]
        let loaded = noDevices.withUnsafeMutableBufferPointer { devices -> OpaquePointer? in
            var mp = llama_model_default_params()
            mp.devices = devices.baseAddress
            mp.n_gpu_layers = 0
            mp.load_mode = LLAMA_LOAD_MODE_MMAP
            mp.use_extra_bufts = false
            return llama_model_load_from_file(path, mp)
        }
        guard let loaded else {
            throw EmbedError.backendUnavailable("loading the CPU model failed\(lastLlamaError())")
        }
        cpuModel = loaded
        return loaded
    }

    /// Replaces the context with one on `target`. Must run on the inference queue with no request in flight.
    /// The old context is freed first (its KV cache and compute buffers are not needed any more, and a Metal
    /// context that saw a refused command buffer is unusable anyway), so at most one context exists at a time.
    /// - cpu: on failure no backend is left (backend = .none) and the error is thrown; requests then get 503.
    /// - metal: on failure falls back to the CPU context so requests are still served (slower); throws only if
    ///   that fails too.
    func switchBackend(to target: Backend) throws {
        freeContext()
        switch target {
        case .cpu:
            do {
                let m = try loadCPUModel()
                var cp = baseParams
                cp.op_offload = false // never move a CPU op to a GPU device (there is none, but be explicit)
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
                do {
                    let made = try LlamaEmbedder.makeContext(m, cp)
                    ctx = made.0
                    batch = made.1
                } catch {
                    throw EmbedError.backendUnavailable("creating the CPU context failed\(lastLlamaError())")
                }
                backend = .cpu
                backendError = nil
            } catch {
                backend = .none
                backendError = "\(error)"
                throw error
            }
        case .metal:
            do {
                let made = try LlamaEmbedder.makeContext(model, baseParams)
                ctx = made.0
                batch = made.1
                backend = .metal
                backendError = nil
                if let cpuModel { llama_model_free(cpuModel) }
                cpuModel = nil
            } catch {
                let why = "creating the Metal context failed\(lastLlamaError()); serving on the CPU"
                try switchBackend(to: .cpu)
                backendError = why
            }
        case .none:
            backend = .none
        }
    }

    /// Tokenise like llama-server: add_special = true, parse_special = true.
    func tokenize(_ text: String) -> [llama_token] {
        let bytes = Array(text.utf8CString) // NUL terminated
        let len = Int32(bytes.count - 1)
        var capacity = Int(len) + 16
        var tokens = [llama_token](repeating: 0, count: capacity)
        var n = llama_tokenize(vocab, bytes, len, &tokens, Int32(capacity), true, true)
        if n < 0 && n != Int32.min {
            capacity = Int(-n)
            tokens = [llama_token](repeating: 0, count: capacity)
            n = llama_tokenize(vocab, bytes, len, &tokens, Int32(capacity), true, true)
        }
        return n > 0 ? Array(tokens.prefix(Int(n))) : []
    }

    /// Embeds every prompt; output order matches input order.
    /// Short prompts are packed into one batch on distinct sequence ids,
    /// prompts longer than the batch are processed alone in chunks (valid for last-token pooling).
    func embed(_ prompts: [[llama_token]]) throws -> [[Float]] {
        guard ctx != nil, batch != nil else {
            throw EmbedError.backendUnavailable(backendError ?? "no llama context")
        }
        for p in prompts {
            if p.isEmpty { throw EmbedError.emptyInput }
            if p.count > nCtx { throw EmbedError.tooLarge(tokens: p.count, limit: nCtx) }
        }

        var results = [[Float]](repeating: [], count: prompts.count)
        var group: [Int] = []
        var groupTokens = 0

        func flush() throws {
            guard !group.isEmpty else { return }
            let out = try runGroup(group.map { prompts[$0] })
            for (k, idx) in group.enumerated() { results[idx] = out[k] }
            group.removeAll()
            groupTokens = 0
        }

        for (i, p) in prompts.enumerated() {
            if p.count > nBatch {
                try flush()
                results[i] = try runLong(p)
                continue
            }
            if groupTokens + p.count > nBatch || group.count >= nSeqMax {
                try flush()
            }
            group.append(i)
            groupTokens += p.count
        }
        try flush()
        return results
    }

    private func clearMemory() {
        if let mem = llama_get_memory(ctx) {
            llama_memory_clear(mem, true)
        }
    }

    private func add(_ token: llama_token, pos: Int, seq: Int32, output: Bool) throws {
        let idx = llama_batch_ext_add_token(batch, seq, token)
        if idx < 0 { throw EmbedError.batchFailed }
        let positions: [llama_pos] = [llama_pos(pos), 0, 0, 0]
        _ = llama_batch_ext_set_pos(batch, idx, positions)
        _ = llama_batch_ext_set_output_embd(batch, idx, output)
    }

    private func process(tokens: Int, sequences: Int) throws {
        let ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
        if ret != 0 { throw EmbedError.decodeFailed(ret) }
        onBatch?(tokens, sequences)
    }

    private func pooled(seq: Int32) throws -> [Float] {
        guard let ptr = llama_get_embeddings_seq(ctx, seq) else { throw EmbedError.noEmbedding }
        return LlamaEmbedder.normalize(UnsafeBufferPointer(start: ptr, count: nEmbd))
    }

    private func runGroup(_ group: [[llama_token]]) throws -> [[Float]] {
        clearMemory()
        llama_batch_ext_clear(batch)
        for (s, tokens) in group.enumerated() {
            for (j, t) in tokens.enumerated() {
                try add(t, pos: j, seq: Int32(s), output: j == tokens.count - 1)
            }
        }
        try process(tokens: group.reduce(0) { $0 + $1.count }, sequences: group.count)
        return try (0..<group.count).map { try pooled(seq: Int32($0)) }
    }

    private func runLong(_ tokens: [llama_token]) throws -> [Float] {
        clearMemory()
        var off = 0
        while off < tokens.count {
            let end = min(off + nBatch, tokens.count)
            llama_batch_ext_clear(batch)
            for j in off..<end {
                try add(tokens[j], pos: j, seq: 0, output: j == tokens.count - 1)
            }
            try process(tokens: end - off, sequences: 1)
            off = end
        }
        return try pooled(seq: 0)
    }

    /// Port of common_embd_normalize(..., embd_norm = 2) from llama.cpp common/common.cpp.
    static func normalize(_ v: UnsafeBufferPointer<Float>) -> [Float] {
        var sum = 0.0
        for x in v { sum += Double(x * x) }
        sum = sum.squareRoot()
        let norm: Float = sum > 0.0 ? Float(1.0 / sum) : 0.0
        return v.map { $0 * norm }
    }
}
