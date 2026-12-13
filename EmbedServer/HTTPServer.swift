import Foundation
import Network

struct HTTPRequest {
    let method: String
    let path: String
    let headers: [String: String] // lower-cased names
    let body: Data
}

struct HTTPResponse {
    var status: Int
    var contentType = "application/json; charset=utf-8"
    var body: Data

    static func json(_ status: Int, _ text: String) -> HTTPResponse {
        HTTPResponse(status: status, body: Data(text.utf8))
    }

    static func jsonObject(_ status: Int, _ object: [String: Any]) -> HTTPResponse {
        jsonValue(status, object)
    }

    /// Any JSON container (object or array, e.g. the TEI rerank response).
    static func jsonValue(_ status: Int, _ object: Any) -> HTTPResponse {
        guard JSONSerialization.isValidJSONObject(object),
              let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
            return error(500, "could not encode JSON", type: "server_error")
        }
        return HTTPResponse(status: status, body: data)
    }

    static func error(_ status: Int, _ message: String, type: String) -> HTTPResponse {
        json(status, "{\"error\":{\"code\":\(status),\"message\":\(jsonString(message)),\"type\":\"\(type)\"}}")
    }

    static func reason(_ status: Int) -> String {
        switch status {
        case 200: return "OK"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 411: return "Length Required"
        case 413: return "Payload Too Large"
        case 431: return "Request Header Fields Too Large"
        case 500: return "Internal Server Error"
        case 501: return "Not Implemented"
        case 503: return "Service Unavailable"
        default: return "Status"
        }
    }
}

func jsonString(_ s: String) -> String {
    if let d = try? JSONSerialization.data(withJSONObject: [s], options: []),
       let t = String(data: d, encoding: .utf8) {
        return String(t.dropFirst().dropLast()) // strip [ ]
    }
    return "\"\""
}

/// Minimal HTTP/1.1 server on NWListener. One request per connection (Connection: close).
final class HTTPServer: @unchecked Sendable {
    typealias Handler = (HTTPRequest, @escaping (HTTPResponse) -> Void) -> Void

    let port: UInt16
    private let handler: Handler
    private let queue = DispatchQueue(label: "embedserver.http", qos: .userInitiated)
    private var listener: NWListener?
    var onStateChange: ((String) -> Void)?

    init(port: UInt16, handler: @escaping Handler) {
        self.port = port
        self.handler = handler
    }

    func start() {
        stop()
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            onStateChange?("invalid port \(port)")
            return
        }
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        params.includePeerToPeer = false
        do {
            let l = try NWListener(using: params, on: nwPort)
            l.service = NWListener.Service(name: "embed-server", type: "_http._tcp")
            l.newConnectionHandler = { [weak self] conn in
                guard let self else { conn.cancel(); return }
                HTTPConnection(conn: conn, handler: self.handler).start(on: self.queue)
            }
            l.stateUpdateHandler = { [weak self, weak l] st in
                guard let self else { return }
                switch st {
                case .ready: self.onStateChange?("listening")
                case .waiting(let e): self.onStateChange?("waiting: \(e)")
                case .failed(let e):
                    self.onStateChange?("failed: \(e), retrying")
                    l?.cancel()
                    self.queue.asyncAfter(deadline: .now() + 2) { [weak self] in
                        guard let self, self.listener === l else { return }
                        self.start()
                    }
                case .cancelled: self.onStateChange?("stopped")
                default: break
                }
            }
            listener = l
            l.start(queue: queue)
        } catch {
            onStateChange?("listener error: \(error)")
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }
}

private final class HTTPConnection: @unchecked Sendable {
    private static let maxHeader = 64 * 1024
    private static let maxBody = 64 * 1024 * 1024
    private static let headerEnd = Data("\r\n\r\n".utf8)

    private let conn: NWConnection
    private let handler: HTTPServer.Handler
    private var buffer = Data()
    private var sentContinue = false
    private var done = false

    init(conn: NWConnection, handler: @escaping HTTPServer.Handler) {
        self.conn = conn
        self.handler = handler
    }

    func start(on queue: DispatchQueue) {
        conn.start(queue: queue)
        receive()
    }

    private func receive() {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { data, _, isComplete, error in
            if let data, !data.isEmpty { self.buffer.append(data) }
            if self.parse() { return }
            if isComplete || error != nil {
                self.conn.cancel()
                return
            }
            self.receive()
        }
    }

    /// Returns true once a response has been (or is being) produced.
    private func parse() -> Bool {
        guard let headRange = buffer.range(of: HTTPConnection.headerEnd) else {
            if buffer.count > HTTPConnection.maxHeader {
                send(.error(431, "headers too large", type: "invalid_request_error"))
                return true
            }
            return false
        }
        let head = String(decoding: buffer[buffer.startIndex..<headRange.lowerBound], as: UTF8.self)
        var lines = head.components(separatedBy: "\r\n")
        let requestLine = lines.removeFirst().split(separator: " ")
        guard requestLine.count >= 2 else {
            send(.error(400, "malformed request line", type: "invalid_request_error"))
            return true
        }
        var headers: [String: String] = [:]
        for line in lines {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            headers[name] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        if headers["transfer-encoding"]?.lowercased().contains("chunked") == true {
            send(.error(411, "chunked request bodies are not supported, send Content-Length", type: "invalid_request_error"))
            return true
        }
        let length = Int(headers["content-length"] ?? "0") ?? -1
        if length < 0 || length > HTTPConnection.maxBody {
            send(.error(413, "invalid or too large Content-Length", type: "invalid_request_error"))
            return true
        }
        let bodyStart = headRange.upperBound
        let available = buffer.endIndex - bodyStart
        if available < length {
            if !sentContinue, headers["expect"]?.lowercased() == "100-continue" {
                sentContinue = true
                conn.send(content: Data("HTTP/1.1 100 Continue\r\n\r\n".utf8), completion: .contentProcessed { _ in })
            }
            return false
        }
        let body = buffer.subdata(in: bodyStart..<(bodyStart + length))
        var path = String(requestLine[1])
        if let q = path.firstIndex(of: "?") { path = String(path[..<q]) }
        let req = HTTPRequest(method: String(requestLine[0]).uppercased(), path: path, headers: headers, body: body)
        handler(req) { [self] resp in send(resp) }
        return true
    }

    private func send(_ resp: HTTPResponse) {
        guard !done else { return }
        done = true
        var head = "HTTP/1.1 \(resp.status) \(HTTPResponse.reason(resp.status))\r\n"
        head += "Content-Type: \(resp.contentType)\r\n"
        head += "Content-Length: \(resp.body.count)\r\n"
        head += "Access-Control-Allow-Origin: *\r\n"
        head += "Access-Control-Allow-Headers: *\r\n"
        head += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        head += "Server: embed-server\r\n"
        head += "Connection: close\r\n\r\n"
        var out = Data(head.utf8)
        out.append(resp.body)
        conn.send(content: out, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { [conn] _ in
            conn.cancel()
        })
    }
}
