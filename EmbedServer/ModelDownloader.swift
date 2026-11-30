import Foundation

/// Downloads GGUF files into Application Support/Models with progress.
final class ModelDownloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    static var modelsDirectory: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// Local file for a remote URL: the last path component (e.g. Qwen3-Embedding-4B-Q8_0.gguf).
    static func localURL(for remote: URL) -> URL {
        var name = remote.lastPathComponent
        if name.isEmpty || name == "/" { name = "model.gguf" }
        return modelsDirectory.appendingPathComponent(name)
    }

    private var session: URLSession!
    private var task: URLSessionDownloadTask?
    private var destination: URL?
    private var onProgress: ((Double) -> Void)?
    private var onDone: ((Result<URL, Error>) -> Void)?

    override init() {
        super.init()
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 24 * 3600
        config.waitsForConnectivity = true
        session = URLSession(configuration: config, delegate: self, delegateQueue: .main)
    }

    func cancel() {
        task?.cancel()
        task = nil
        onDone = nil
        onProgress = nil
    }

    /// Callbacks arrive on the main queue.
    func download(_ remote: URL, progress: @escaping (Double) -> Void, completion: @escaping (Result<URL, Error>) -> Void) {
        cancel()
        destination = ModelDownloader.localURL(for: remote)
        onProgress = progress
        onDone = completion
        var request = URLRequest(url: remote)
        request.setValue("embed-server", forHTTPHeaderField: "User-Agent")
        let t = session.downloadTask(with: request)
        task = t
        t.resume()
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        guard downloadTask === task, totalBytesExpectedToWrite > 0 else { return }
        onProgress?(Double(totalBytesWritten) / Double(totalBytesExpectedToWrite))
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard downloadTask === task, let dest = destination else { return }
        if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            finish(.failure(DownloadError.http(http.statusCode)))
            return
        }
        do {
            let fm = FileManager.default
            if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
            try fm.moveItem(at: location, to: dest) // must happen before this method returns
            var url = dest
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try? url.setResourceValues(values)
            finish(.success(dest))
        } catch {
            finish(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard task === self.task, let error else { return }
        finish(.failure(error))
    }

    private func finish(_ result: Result<URL, Error>) {
        let done = onDone
        task = nil
        onDone = nil
        onProgress = nil
        done?(result)
    }
}

enum DownloadError: Error, CustomStringConvertible {
    case http(Int)
    var description: String {
        switch self {
        case .http(let code): return "download failed: HTTP \(code)"
        }
    }
}
