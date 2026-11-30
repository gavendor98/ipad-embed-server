import Foundation
import llama

/// Owns the loaded model and serialises all inference on one queue.
final class EmbeddingEngine: @unchecked Sendable {
    enum State: Equatable {
        case empty
        case loading(String)
        case ready(String)
        case failed(String)
    }

    let queue = DispatchQueue(label: "embedserver.inference", qos: .userInitiated)

    private let lock = NSLock()
    private var _state: State = .empty
    private var _modelName = ""
    private var _nEmbd = 0
    private var embedder: LlamaEmbedder? // only touched on `queue`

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

    private func setState(_ s: State, name: String? = nil, nEmbd: Int? = nil) {
        lock.lock()
        _state = s
        if let name { _modelName = name }
        if let nEmbd { _nEmbd = nEmbd }
        lock.unlock()
    }

    /// Frees the current model (if any) and loads `url`. Completion runs on the inference queue.
    func load(url: URL, completion: @escaping (State) -> Void) {
        let name = url.lastPathComponent
        setState(.loading(name), name: name)
        queue.async {
            self.embedder = nil // free the old model before allocating the new one
            do {
                let e = try LlamaEmbedder(path: url.path)
                self.embedder = e
                self.setState(.ready("\(e.description), n_embd \(e.nEmbd)"), nEmbd: e.nEmbd)
            } catch {
                self.setState(.failed("\(error)"))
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
            let tokenised: [[llama_token]] = prompts.map {
                switch $0 {
                case .text(let s): return e.tokenize(s)
                case .tokens(let t): return t.map { llama_token($0) }
                }
            }
            do {
                let vecs = try e.embed(tokenised)
                completion(.success(Output(embeddings: vecs, tokenCounts: tokenised.map(\.count))))
            } catch {
                completion(.failure(error))
            }
        }
    }
}

struct EngineUnavailable: Error {}
