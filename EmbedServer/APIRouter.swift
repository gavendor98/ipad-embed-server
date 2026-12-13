import Foundation

/// llama-server compatible routes:
///   POST /v1/embeddings, /embeddings  (OpenAI format)
///   POST /embedding                    (llama-server native format)
///   GET  /health, /v1/health, /v1/models, /models
/// plus GET /memory (memory telemetry, entitlements, load parameters, recent memory events).
final class APIRouter: @unchecked Sendable {
    private let engine: EmbeddingEngine
    private let created = Int(Date().timeIntervalSince1970)
    /// Called on the inference queue after each successful embedding request with the latency in ms.
    var onServed: ((Double) -> Void)?

    init(engine: EmbeddingEngine) {
        self.engine = engine
    }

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
            reply(.jsonObject(200, MemoryReport.full(engine: engine)))
        case ("GET", "/"):
            reply(HTTPResponse(status: 200, contentType: "text/plain; charset=utf-8",
                               body: Data("embed-server: POST /v1/embeddings, POST /embedding, GET /health, GET /v1/models, GET /memory\n".utf8)))
        case ("POST", "/v1/embeddings"), ("POST", "/embeddings"):
            embeddings(req, oaiCompat: true, reply)
        case ("POST", "/embedding"):
            embeddings(req, oaiCompat: false, reply)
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

    /// llama-server shape (`{"status":"ok"}` / 503 error) plus "memory", "model_state" and "backend" keys.
    private func health() -> HTTPResponse {
        let memory = MemoryReport.summary()
        if engine.isReady {
            return .jsonObject(200, ["status": "ok", "memory": memory, "model_state": engine.state.text,
                                     "backend": engine.backend])
        }
        return .jsonObject(503, [
            "error": ["code": 503, "message": "Loading model", "type": "unavailable_error"] as [String: Any],
            "memory": memory,
            "model_state": engine.state.text,
            "backend": engine.backend,
        ])
    }

    private func models() -> HTTPResponse {
        let name = jsonString(engine.modelName)
        let body = "{\"object\":\"list\",\"data\":[{\"id\":\(name),\"object\":\"model\",\"created\":\(created),"
            + "\"owned_by\":\"llamacpp\",\"meta\":{\"n_embd\":\(engine.nEmbd),\"n_ctx\":\(engine.nCtx),"
            + "\"pooling\":\"last\",\"ready\":\(engine.isReady)}}]}"
        return .json(200, body)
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
                if error is EngineUnavailable {
                    reply(self.unavailable())
                } else if let e = error as? EmbedError {
                    let type = e.isClientError ? "invalid_request_error"
                        : (e.httpStatus == 503 ? "unavailable_error" : "server_error")
                    reply(.error(e.httpStatus, e.description, type: type))
                } else {
                    reply(.error(500, "\(error)", type: "server_error"))
                }
            case .success(let out):
                let body = oai
                    ? self.formatOAI(out, model: requestModel ?? self.engine.modelName, base64: base64)
                    : self.formatNative(out)
                reply(HTTPResponse(status: 200, body: Data(body.utf8)))
                self.onServed?(Date().timeIntervalSince(start) * 1000)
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
