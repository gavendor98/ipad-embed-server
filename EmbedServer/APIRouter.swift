import Foundation

/// llama-server compatible routes:
///   POST /v1/embeddings, /embeddings  (OpenAI format)
///   POST /embedding                    (llama-server native format)
///   POST /v1/rerank, /rerank, /v1/reranking, /reranking  (llama-server --reranking: Jina format, TEI with "texts")
///   GET  /health, /v1/health, /v1/models, /models
/// plus GET /memory (memory telemetry, entitlements, load parameters of both models, recent memory events).
final class APIRouter: @unchecked Sendable {
    private let engine: EmbeddingEngine
    private let reranker: EmbeddingEngine
    private let created = Int(Date().timeIntervalSince1970)
    /// Called on the slot's inference queue after each successful request with the latency in ms.
    var onServed: ((ModelKind, Double) -> Void)?

    init(engine: EmbeddingEngine, reranker: EmbeddingEngine) {
        self.engine = engine
        self.reranker = reranker
    }

    private static let rerankPaths: Set<String> = ["/v1/rerank", "/rerank", "/v1/reranking", "/reranking"]

    func handle(_ req: HTTPRequest, _ reply: @escaping (HTTPResponse) -> Void) {
        if req.method == "OPTIONS" {
            reply(HTTPResponse(status: 204, body: Data()))
            return
        }
        switch (req.method, req.path) {
        case ("GET", "/health"), ("GET", "/v1/health"):
            reply(health())
        case ("GET", "/v1/models"), ("GET", "/models"):
            reply(models())
        case ("GET", "/memory"):
            reply(.jsonObject(200, MemoryReport.full(engine: engine, reranker: reranker)))
        case ("GET", "/"):
            reply(HTTPResponse(status: 200, contentType: "text/plain; charset=utf-8",
                               body: Data(("embed-server: POST /v1/embeddings, POST /embedding, POST /v1/rerank, "
                                           + "GET /health, GET /v1/models, GET /memory\n").utf8)))
        case ("POST", "/v1/embeddings"), ("POST", "/embeddings"):
            embeddings(req, oaiCompat: true, reply)
        case ("POST", "/embedding"):
            embeddings(req, oaiCompat: false, reply)
        case ("POST", let p) where APIRouter.rerankPaths.contains(p):
            rerank(req, reply)
        case (_, let p) where APIRouter.rerankPaths.contains(p):
            reply(.error(405, "Method Not Allowed", type: "invalid_request_error"))
        case (_, "/v1/embeddings"), (_, "/embeddings"), (_, "/embedding"),
             (_, "/health"), (_, "/v1/health"), (_, "/v1/models"), (_, "/models"), (_, "/memory"):
            reply(.error(405, "Method Not Allowed", type: "invalid_request_error"))
        default:
            reply(.error(404, "File Not Found", type: "not_found_error"))
        }
    }

    private func unavailable() -> HTTPResponse {
        .error(503, "Loading model", type: "unavailable_error")
    }

    /// llama-server shape (`{"status":"ok"}` / 503 error) plus "memory" and "models" (embedder and reranker:
    /// model, state, backend, file size, footprint). 200 as soon as either model is ready, so a client that
    /// only reranks is not held back by the embedder (check models.<slot>.ready per role). "model_state" and
    /// "backend" stay the embedder's, as in v0.2.
    private func health() -> HTTPResponse {
        var body: [String: Any] = [
            "memory": MemoryReport.summary(),
            "models": ["embedder": engine.summary, "reranker": reranker.summary] as [String: Any],
            "model_state": engine.state.text,
            "backend": engine.backend,
        ]
        if engine.isReady || reranker.isReady {
            body["status"] = "ok"
            return .jsonObject(200, body)
        }
        body["error"] = ["code": 503, "message": "Loading model", "type": "unavailable_error"] as [String: Any]
        return .jsonObject(503, body)
    }

    /// The embedder first (clients read data[0]), then the reranker if one is loaded or loading.
    private func models() -> HTTPResponse {
        var data: [[String: Any]] = [[
            "id": engine.modelName, "object": "model", "created": created, "owned_by": "llamacpp",
            "meta": ["n_embd": engine.nEmbd, "n_ctx": engine.nCtx, "pooling": ModelKind.embedding.rawValue,
                     "ready": engine.isReady] as [String: Any],
        ]]
        if !reranker.modelName.isEmpty {
            data.append([
                "id": reranker.modelName, "object": "model", "created": created, "owned_by": "llamacpp",
                "meta": ["n_ctx": reranker.nCtx, "pooling": ModelKind.rerank.rawValue,
                         "ready": reranker.isReady] as [String: Any],
            ])
        }
        return .jsonObject(200, ["object": "list", "data": data])
    }

    /// Maps an engine failure to llama-server's error shape.
    private func failure(_ error: Error) -> HTTPResponse {
        if error is EngineUnavailable { return unavailable() }
        if let e = error as? EmbedError {
            let type = e.isClientError ? "invalid_request_error"
                : (e.httpStatus == 503 ? "unavailable_error" : "server_error")
            return .error(e.httpStatus, e.description, type: type)
        }
        return .error(500, "\(error)", type: "server_error")
    }

    private struct BadRequest: Error {
        let message: String
    }

    /// Port of parse_item in handle_rerank_impl (llama.cpp tools/server/server-context.cpp, b12864): a string,
    /// or {"text": string | [string]} (array elements concatenated). Images need --mmproj there; this server has
    /// no multimodal projector, so they are refused with llama-server's message for that case.
    private func rerankItem(_ item: Any) throws -> String {
        if let s = item as? String { return s }
        guard let obj = item as? [String: Any] else {
            throw BadRequest(message: "rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}")
        }
        if obj["video"] != nil || obj["fps"] != nil || obj["max_frames"] != nil {
            throw BadRequest(message: "video/fps/max_frames are not supported for rerank input")
        }
        var out = ""
        switch obj["text"] ?? NSNull() {
        case is NSNull:
            break
        case let s as String:
            out += s
        case let arr as [Any]:
            for t in arr {
                guard let s = t as? String else { throw BadRequest(message: "\"text\" array elements must be strings") }
                out += s
            }
        default:
            throw BadRequest(message: "\"text\" must be a string or an array of strings")
        }
        if let image = obj["image"], !(image is NSNull) {
            throw BadRequest(message: "multimodal rerank input requires --mmproj")
        }
        return out
    }

    /// Port of handle_rerank_impl + format_response_rerank (llama.cpp tools/server, b12864). Jina format
    /// {"query", "documents"[, "top_n"]} -> {"model", "object", "usage", "results": [{"index", "relevance_score"}]};
    /// TEI format (body has "texts") -> [{"index", "score"[, "text" with "return_text"]}]. Results are sorted by
    /// score, highest first, and cut to top_n (default: all documents).
    private func rerank(_ req: HTTPRequest, _ reply: @escaping (HTTPResponse) -> Void) {
        let start = Date()
        guard reranker.isReady else {
            if case .loading = reranker.state {
                reply(unavailable())
            } else {
                let why: String
                if case .failed(let w) = reranker.state { why = " (last load failed: \(w))" } else { why = "" }
                reply(.error(501, "This server does not support reranking: no reranker is loaded\(why). "
                             + "Load one in Settings -> Reranker (README: Reranker).", type: "not_supported_error"))
            }
            return
        }
        guard let body = (try? JSONSerialization.jsonObject(with: req.body)) as? [String: Any] else {
            reply(.error(400, "request body must be a JSON object", type: "invalid_request_error"))
            return
        }
        let isTEI = body["texts"] != nil
        let query: String
        let documents: [String]
        do {
            guard let q = body["query"] else { throw BadRequest(message: "\"query\" must be provided") }
            query = try rerankItem(q)
            guard let docs = (body["documents"] ?? body["texts"]) as? [Any], !docs.isEmpty else {
                throw BadRequest(message: "\"documents\" must be a non-empty array of strings or objects")
            }
            documents = try docs.map(rerankItem)
        } catch let e as BadRequest {
            reply(.error(400, e.message, type: "invalid_request_error"))
            return
        } catch {
            reply(.error(400, "\(error)", type: "invalid_request_error"))
            return
        }
        // json_value(body, "top_n", n_docs): a missing or non-numeric top_n means all documents.
        var topN = documents.count
        if let n = body["top_n"] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
            topN = n.intValue
        }
        if topN < 0 {
            reply(.error(400, "\"top_n\" must be >= 0", type: "invalid_request_error"))
            return
        }
        let returnText = isTEI && (body["return_text"] as? Bool ?? false)
        let requestModel = body["model"] as? String
        reranker.rerank(query: query, documents: documents) { [weak self] result in
            guard let self else { return }
            switch result {
            case .failure(let error):
                reply(self.failure(error))
            case .success(let out):
                let label = isTEI ? "score" : "relevance_score"
                // Stable sort (std::sort in llama-server leaves ties in unspecified order).
                let order = out.scores.indices.sorted { a, b in
                    out.scores[a] != out.scores[b] ? out.scores[a] > out.scores[b] : a < b
                }
                let results: [[String: Any]] = order.prefix(min(topN, order.count)).map { i in
                    var elem: [String: Any] = ["index": i, label: Double(out.scores[i])]
                    if returnText { elem["text"] = documents[i] }
                    return elem
                }
                if isTEI {
                    reply(.jsonValue(200, results))
                } else {
                    let tokens = out.tokenCounts.reduce(0, +)
                    reply(.jsonObject(200, [
                        "model": requestModel ?? self.reranker.modelName,
                        "object": "list",
                        "usage": ["prompt_tokens": tokens, "total_tokens": tokens],
                        "results": results,
                    ]))
                }
                self.onServed?(.rerank, Date().timeIntervalSince(start) * 1000)
            }
        }
    }

    /// Same input shapes as llama-server: string, [string], [int] (one tokenised prompt), [[int]], or a mix.
    private func parsePrompts(_ value: Any) -> [EmbeddingEngine.Prompt]? {
        func tokens(_ arr: [Any]) -> [Int32]? {
            var out: [Int32] = []
            for v in arr {
                guard let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
                out.append(n.int32Value)
            }
            return out
        }
        if let s = value as? String { return [.text(s)] }
        guard let arr = value as? [Any] else { return nil }
        if !arr.isEmpty, let t = tokens(arr) { return [.tokens(t)] }
        var out: [EmbeddingEngine.Prompt] = []
        for item in arr {
            if let s = item as? String {
                out.append(.text(s))
            } else if let sub = item as? [Any], let t = tokens(sub) {
                out.append(.tokens(t))
            } else if let obj = item as? [String: Any], let s = obj["content"] as? String {
                out.append(.text(s))
            } else {
                return nil
            }
        }
        return out
    }

    private func embeddings(_ req: HTTPRequest, oaiCompat: Bool, _ reply: @escaping (HTTPResponse) -> Void) {
        let start = Date()
        guard engine.isReady else { reply(unavailable()); return }
        guard let obj = (try? JSONSerialization.jsonObject(with: req.body)) as? [String: Any] else {
            reply(.error(400, "request body must be a JSON object", type: "invalid_request_error"))
            return
        }
        var oai = oaiCompat
        let raw: Any
        if let input = obj["input"] {
            raw = input
        } else if let content = obj["content"] {
            oai = false // "content" field is not OAI compatible (same as llama-server)
            raw = content
        } else {
            reply(.error(400, "\"input\" or \"content\" must be provided", type: "invalid_request_error"))
            return
        }
        var base64 = false
        if let fmt = obj["encoding_format"] {
            guard let f = fmt as? String, f == "float" || f == "base64" else {
                reply(.error(400, "The format to return the embeddings in. Can be either float or base64", type: "invalid_request_error"))
                return
            }
            base64 = f == "base64"
        }
        guard let prompts = parsePrompts(raw) else {
            reply(.error(400, "\"input\" must be a string, an array of strings or an array of token arrays", type: "invalid_request_error"))
            return
        }
        if prompts.isEmpty {
            reply(.error(400, "\"input\" must not be empty", type: "invalid_request_error"))
            return
        }
        let requestModel = obj["model"] as? String
        engine.embed(prompts) { [weak self] result in
            guard let self else { return }
            switch result {
            case .failure(let error):
                reply(self.failure(error))
            case .success(let out):
                let body = oai
                    ? self.formatOAI(out, model: requestModel ?? self.engine.modelName, base64: base64)
                    : self.formatNative(out)
                reply(HTTPResponse(status: 200, body: Data(body.utf8)))
                self.onServed?(.embedding, Date().timeIntervalSince(start) * 1000)
            }
        }
    }

    private func appendVector(_ v: [Float], to s: inout String) {
        s += "["
        var first = true
        for f in v {
            if !first { s += "," }
            first = false
            s += f.isFinite ? "\(f)" : "0"
        }
        s += "]"
    }

    private func base64(_ v: [Float]) -> String {
        let data = v.withUnsafeBufferPointer { Data(buffer: $0) } // little-endian float32, like llama-server
        return data.base64EncodedString()
    }

    /// Mirrors format_embeddings_response_oaicompat() in llama.cpp tools/server.
    private func formatOAI(_ out: EmbeddingEngine.Output, model: String, base64 useBase64: Bool) -> String {
        let total = out.tokenCounts.reduce(0, +)
        var s = "{\"model\":\(jsonString(model)),\"object\":\"list\","
        s += "\"usage\":{\"prompt_tokens\":\(total),\"total_tokens\":\(total)},\"data\":["
        s.reserveCapacity(out.embeddings.count * (out.embeddings.first?.count ?? 0) * 14 + 256)
        for (i, v) in out.embeddings.enumerated() {
            if i > 0 { s += "," }
            s += "{\"embedding\":"
            if useBase64 {
                s += "\"\(base64(v))\",\"index\":\(i),\"object\":\"embedding\",\"encoding_format\":\"base64\"}"
            } else {
                appendVector(v, to: &s)
                s += ",\"index\":\(i),\"object\":\"embedding\"}"
            }
        }
        s += "]}"
        return s
    }

    /// llama-server /embedding format: [{"index": i, "embedding": [[...]]}].
    private func formatNative(_ out: EmbeddingEngine.Output) -> String {
        var s = "["
        s.reserveCapacity(out.embeddings.count * (out.embeddings.first?.count ?? 0) * 14 + 64)
        for (i, v) in out.embeddings.enumerated() {
            if i > 0 { s += "," }
            s += "{\"index\":\(i),\"embedding\":["
            appendVector(v, to: &s)
            s += "]}"
        }
        s += "]"
        return s
    }
}
