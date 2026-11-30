import Foundation

struct LocalModel: Identifiable, Hashable {
    let name: String
    let bytes: UInt64
    var id: String { name }
}

/// Downloads GGUF files into the app's Documents folder with progress. Documents is visible in the Files app
/// (UIFileSharingEnabled + LSSupportsOpeningDocumentsInPlace), so models can also be copied in by hand.
final class ModelDownloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    static var modelsDirectory: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    /// Every *.gguf in Documents, sorted by name.
    static func localModels() -> [LocalModel] {
        let fm = FileManager.default
        let items = (try? fm.contentsOfDirectory(at: modelsDirectory, includingPropertiesForKeys: [.fileSizeKey],
                                                 options: [.skipsHiddenFiles])) ?? []
        return items
            .filter { $0.pathExtension.lowercased() == "gguf" }
            .map { url in
                let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
                return LocalModel(name: url.lastPathComponent, bytes: UInt64(max(0, size)))
            }
            .sorted { $0.name < $1.name }
    }

    /// v0.1.0 kept models in Application Support/Models; move them to Documents (same volume, no copy).
    static func migrateLegacyModels() {
        let fm = FileManager.default
        let legacy = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Models", isDirectory: true)
        guard let items = try? fm.contentsOfDirectory(at: legacy, includingPropertiesForKeys: nil) else { return }
        for item in items where item.pathExtension.lowercased() == "gguf" {
            let dest = modelsDirectory.appendingPathComponent(item.lastPathComponent)
            if fm.fileExists(atPath: dest.path) {
                try? fm.removeItem(at: item)
            } else {
                try? fm.moveItem(at: item, to: dest)
            }
        }
        try? fm.removeItem(at: legacy)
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
