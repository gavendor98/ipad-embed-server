import Foundation
import SwiftUI
import UIKit

@MainActor
final class AppState: ObservableObject {
    static let defaultModelURL = "https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf"
    static let defaultPort: UInt16 = 5006

    @Published var modelURLText: String
    @Published var portText: String
    @Published private(set) var status = "starting"
    @Published private(set) var listenerStatus = "stopped"
    @Published private(set) var downloadProgress: Double?
    @Published private(set) var modelName = "-"
    @Published private(set) var modelInfo = ""
    @Published private(set) var requestsServed = 0
    @Published private(set) var lastLatencyMs: Double?
    @Published private(set) var ipAddress = "-"
    @Published private(set) var port: UInt16

    let engine = EmbeddingEngine()
    private let router: APIRouter
    private let downloader = ModelDownloader()
    private var server: HTTPServer?
    private var activeModelURL: String?
    private var started = false

    private let defaults = UserDefaults.standard

    init() {
        let url = defaults.string(forKey: "modelURL") ?? AppState.defaultModelURL
        let savedPort = defaults.integer(forKey: "port")
        let port = (1...65535).contains(savedPort) ? UInt16(savedPort) : AppState.defaultPort
        modelURLText = url
        portText = String(port)
        self.port = port
        router = APIRouter(engine: engine)
        router.onServed = { [weak self] ms in
            Task { @MainActor in
                self?.requestsServed += 1
                self?.lastLatencyMs = ms
            }
        }
    }

    // MARK: lifecycle

    func becameActive() {
        UIApplication.shared.isIdleTimerDisabled = true
        refreshIP()
        startServer() // iOS tears listeners down in the background: always restart
        if !started {
            started = true
            loadModel(urlString: modelURLText)
        }
    }

    func enteredBackground() {
        server?.stop()
        listenerStatus = "stopped (background)"
    }

    func refreshIP() {
        ipAddress = NetworkInfo.localIPv4() ?? "no Wi-Fi"
    }

    // MARK: settings

    func apply() {
        let trimmedURL = modelURLText.trimmingCharacters(in: .whitespacesAndNewlines)
        modelURLText = trimmedURL
        if let p = UInt16(portText.trimmingCharacters(in: .whitespaces)), p > 0 {
            if p != port {
                port = p
                defaults.set(Int(p), forKey: "port")
                startServer()
            }
        } else {
            portText = String(port)
        }
        if trimmedURL != activeModelURL {
            loadModel(urlString: trimmedURL)
        }
    }

    func redownload() {
        guard let remote = URL(string: modelURLText.trimmingCharacters(in: .whitespacesAndNewlines)) else { return }
        try? FileManager.default.removeItem(at: ModelDownloader.localURL(for: remote))
        activeModelURL = nil
        loadModel(urlString: remote.absoluteString)
    }

    // MARK: server

    private func startServer() {
        server?.stop()
        let s = HTTPServer(port: port) { [router] req, reply in router.handle(req, reply) }
        s.onStateChange = { [weak self] st in
            Task { @MainActor in self?.listenerStatus = st }
        }
        server = s
        s.start()
    }

    // MARK: model

    private func loadModel(urlString: String) {
        guard let remote = URL(string: urlString), let scheme = remote.scheme?.lowercased(),
              scheme == "https" || scheme == "http" else {
            status = "invalid model URL"
            engine.markFailed("invalid model URL")
            return
        }
        defaults.set(urlString, forKey: "modelURL")
        activeModelURL = urlString
        let local = ModelDownloader.localURL(for: remote)
        if FileManager.default.fileExists(atPath: local.path) {
            downloader.cancel()
            loadLocal(local, remoteString: urlString)
            return
        }
        status = "downloading \(local.lastPathComponent)"
        engine.markLoading("downloading")
        downloadProgress = 0
        downloader.download(remote, progress: { [weak self] p in
            self?.downloadProgress = p
        }, completion: { [weak self] result in
            guard let self, self.activeModelURL == urlString else { return }
            self.downloadProgress = nil
            switch result {
            case .success(let file): self.loadLocal(file, remoteString: urlString)
            case .failure(let error):
                self.status = "download failed: \(error.localizedDescription)"
                self.engine.markFailed("download failed")
            }
        })
    }

    private func loadLocal(_ file: URL, remoteString: String) {
        status = "loading \(file.lastPathComponent)"
        modelName = file.lastPathComponent
        modelInfo = ""
        engine.load(url: file) { [weak self] state in
            Task { @MainActor in
                guard let self, self.activeModelURL == remoteString else { return }
                switch state {
                case .ready(let info):
                    self.status = "ready"
                    self.modelInfo = info
                    self.removeOtherModels(keeping: file)
                case .failed(let why):
                    self.status = "load failed: \(why)"
                default:
                    break
                }
            }
        }
    }

    /// Frees storage: only the active GGUF is kept.
    private func removeOtherModels(keeping file: URL) {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: ModelDownloader.modelsDirectory, includingPropertiesForKeys: nil) else { return }
        for item in items where item.lastPathComponent != file.lastPathComponent && item.pathExtension.lowercased() == "gguf" {
            try? fm.removeItem(at: item)
        }
    }
}
