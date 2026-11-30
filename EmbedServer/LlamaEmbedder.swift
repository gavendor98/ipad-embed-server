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

    var description: String {
        switch self {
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
final class LlamaEmbedder {
    struct Config: Equatable {
        var nCtx: UInt32 = 1024
        var nUbatch: UInt32 = 512

        static let ctxRange: ClosedRange<UInt32> = 64...32768
        static let ubatchRange: ClosedRange<UInt32> = 32...8192
    }

    static let maxSequences: UInt32 = 8

    private static let backendOnce: Void = { llama_backend_init() }()

    private let model: OpaquePointer
    private let ctx: OpaquePointer
    private let vocab: OpaquePointer
    private let batch: OpaquePointer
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

        guard var ctx = llama_init_from_model(model, cp) else {
            llama_model_free(model)
            throw EmbedError.contextFailed
        }
        if !llama_get_causal_attn(ctx) && llama_n_ubatch(ctx) < llama_n_batch(ctx) {
            // Non-causal (BERT-style) model: the whole sequence must fit in one ubatch.
            llama_free(ctx)
            cp.n_ubatch = cp.n_batch
            guard let wide = llama_init_from_model(model, cp) else {
                llama_model_free(model)
                throw EmbedError.contextFailed
            }
            ctx = wide
        }
        guard let vocab = llama_model_get_vocab(model) else {
            llama_free(ctx)
            llama_model_free(model)
            throw EmbedError.modelLoadFailed("no vocab")
        }
        guard let batch = llama_batch_ext_init(ctx) else {
            llama_free(ctx)
            llama_model_free(model)
            throw EmbedError.batchFailed
        }

        self.model = model
        self.ctx = ctx
        self.vocab = vocab
        self.batch = batch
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
        llama_batch_ext_free(batch)
        llama_free(ctx)
        llama_model_free(model)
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
