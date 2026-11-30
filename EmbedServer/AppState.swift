import Foundation
import SwiftUI
import UIKit

@MainActor
final class AppState: ObservableObject {
    static let defaultModelURL = "https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf"
    static let defaultPort: UInt16 = 5006

    @Published var modelURLText: String
    @Published var portText: String
    @Published var nCtxText: String
    @Published var nUbatchText: String
    @Published var keepAliveInBackground: Bool {
        didSet {
            defaults.set(keepAliveInBackground, forKey: "keepAliveInBackground")
            updateKeepAlive()
        }
    }
    @Published var skipMemoryCheck: Bool {
        didSet { defaults.set(skipMemoryCheck, forKey: "skipMemoryCheck") }
    }
    @Published var screenOffEnabled: Bool {
        didSet { defaults.set(screenOffEnabled, forKey: "screenOffEnabled") }
    }
    @Published var screenOffTimeout: Int {
        didSet { defaults.set(screenOffTimeout, forKey: "screenOffTimeout") }
    }
    @Published private(set) var status = "starting"
    @Published private(set) var listenerStatus = "stopped"
    @Published private(set) var downloadProgress: Double?
    @Published private(set) var modelName = "-"
    @Published private(set) var modelInfo = ""
    @Published private(set) var requestsServed = 0
    @Published private(set) var lastLatencyMs: Double?
    @Published private(set) var ipAddress = "-"
    @Published private(set) var port: UInt16
    @Published private(set) var localModels: [LocalModel] = []
    @Published private(set) var selectedModel: String?
    @Published private(set) var memoryLine = "-"
    @Published private(set) var keepAliveStatus = "off"
    @Published private(set) var backendLine = "none"
    let entitlementLine = EntitlementReport.current.summaryLine

    let engine = EmbeddingEngine()
    private let router: APIRouter
    private let downloader = ModelDownloader()
    private let keepAlive = BackgroundKeepAlive()
    private var server: HTTPServer?
    private var downloadingURL: String?
    private var loadGeneration = 0
    private var config: LlamaEmbedder.Config
    private var started = false
    private var lifecycleObservers: [NSObjectProtocol] = []
    private var switchTask: UIBackgroundTaskIdentifier = .invalid

    private let defaults = UserDefaults.standard

    init() {
        let url = defaults.string(forKey: "modelURL") ?? AppState.defaultModelURL
        let savedPort = defaults.integer(forKey: "port")
        let port = (1...65535).contains(savedPort) ? UInt16(savedPort) : AppState.defaultPort
        var config = LlamaEmbedder.Config()
        let savedCtx = defaults.integer(forKey: "nCtx")
        if LlamaEmbedder.Config.ctxRange.contains(UInt32(clamping: savedCtx)) { config.nCtx = UInt32(savedCtx) }
        let savedUbatch = defaults.integer(forKey: "nUbatch")
        if LlamaEmbedder.Config.ubatchRange.contains(UInt32(clamping: savedUbatch)) { config.nUbatch = UInt32(savedUbatch) }
        self.config = config
        modelURLText = url
        portText = String(port)
        nCtxText = String(config.nCtx)
        nUbatchText = String(config.nUbatch)
        keepAliveInBackground = defaults.bool(forKey: "keepAliveInBackground")
        skipMemoryCheck = defaults.bool(forKey: "skipMemoryCheck")
        screenOffEnabled = defaults.object(forKey: "screenOffEnabled") as? Bool ?? true
        let savedTimeout = defaults.integer(forKey: "screenOffTimeout")
        screenOffTimeout = [10, 20, 60].contains(savedTimeout) ? savedTimeout : 20
        selectedModel = defaults.string(forKey: "selectedModel")
        self.port = port
        router = APIRouter(engine: engine)
        router.onServed = { [weak self] ms in
            Task { @MainActor in
                self?.requestsServed += 1
                self?.lastLatencyMs = ms
                self?.refreshBackend()
            }
        }
        // Metal work is refused while the app is in the background (locked iPad, other app in front), so the
        // engine serves from a CPU context there and from a fresh Metal context in the foreground.
        let nc = NotificationCenter.default
        lifecycleObservers.append(nc.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil,
                                                 queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.switchBackend(background: true) }
        })
        lifecycleObservers.append(nc.addObserver(forName: UIApplication.willEnterForegroundNotification, object: nil,
                                                 queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.switchBackend(background: false) }
        })
        keepAlive.onChange = { [weak self] st in self?.keepAliveStatus = st }
        ModelDownloader.migrateLegacyModels()
        refreshModels()
        MemoryMonitor.shared.record("launch")
        refreshMemory()
    }

    // MARK: lifecycle

    func becameActive() {
        UIApplication.shared.isIdleTimerDisabled = true
        refreshIP()
        refreshModels()
        // Without keep-alive iOS tears the listener down in the background, so restart it unless it survived.
        if server == nil || listenerStatus != "listening" { startServer() }
        if !started {
            started = true
            updateKeepAlive()
            initialLoad()
        }
    }

    func enteredBackground() {
        MemoryMonitor.shared.record("entered background")
        if keepAliveInBackground && keepAlive.isRunning { return }
        server?.stop()
        listenerStatus = "stopped (background)"
    }

    /// Tells the engine which backend to use. The background switch (loading the CPU model, creating its
    /// context) runs inside a background task so iOS does not suspend the app halfway through when
    /// keep-alive is off.
    private func switchBackend(background: Bool) {
        if background && switchTask == .invalid {
            switchTask = UIApplication.shared.beginBackgroundTask(withName: "backend switch") { [weak self] in
                self?.endSwitchTask()
            }
        }
        engine.setBackground(background) { [weak self] _ in
            Task { @MainActor in
                self?.refreshBackend()
                self?.refreshMemory()
                self?.endSwitchTask()
            }
        }
    }

    private func endSwitchTask() {
        guard switchTask != .invalid else { return }
        UIApplication.shared.endBackgroundTask(switchTask)
        switchTask = .invalid
    }

    func refreshBackend() {
        let info = engine.backendInfo
        var line: String
        switch engine.backend {
        case "metal": line = "metal (GPU)"
        case "cpu": line = "cpu, \(info["cpu_threads"] ?? "?") threads (background: Metal not allowed, slower)"
        default: line = "none"
        }
        if let err = info["error"] as? String { line += " · \(err)" }
        backendLine = line
    }

    func refreshMemory() {
        let s = MemoryMonitor.shared.sample()
        let limit = s.limitBytes > 0 ? gib(s.limitBytes) : "n/a"
        memoryLine = "footprint \(gib(s.footprintBytes)) (peak \(gib(MemoryMonitor.shared.peakBytes(s)))) · "
            + "available \(gib(s.availableBytes)) · limit \(limit) · RAM \(gib(MemorySnapshot.physicalBytes))"
    }

    func refreshModels() {
        localModels = ModelDownloader.localModels()
    }

    private func updateKeepAlive() {
        if keepAliveInBackground { keepAlive.start() } else { keepAlive.stop() }
    }

    /// First launch: load the selected Documents model, or download the URL. If the previous launch died
    /// while loading (most likely killed for exceeding the memory limit), do not retry automatically.
    private func initialLoad() {
        if let pending = defaults.string(forKey: "pendingLoad") {
            defaults.removeObject(forKey: "pendingLoad")
            MemoryMonitor.shared.record("previous load of \(pending) did not finish")
            status = "the previous load of \(pending) did not finish (the app was probably killed for exceeding "
                + "its memory limit). Pick a model in Settings to retry."
            engine.markFailed("previous load of \(pending) did not finish")
            modelName = pending
            return
        }
        if let name = selectedModel, localModels.contains(where: { $0.name == name }) {
            loadFile(named: name)
        } else {
            download(urlString: modelURLText)
        }
    }

    func refreshIP() {
        ipAddress = NetworkInfo.localIPv4() ?? "no Wi-Fi"
    }

    // MARK: settings

    /// Applies port, n_ctx and n_ubatch. A changed n_ctx/n_ubatch reloads the selected model.
    func apply() {
        if let p = UInt16(portText.trimmingCharacters(in: .whitespaces)), p > 0 {
            if p != port {
                port = p
                defaults.set(Int(p), forKey: "port")
                startServer()
            }
        } else {
            portText = String(port)
        }
        var next = config
        if let c = UInt32(nCtxText.trimmingCharacters(in: .whitespaces)), LlamaEmbedder.Config.ctxRange.contains(c) {
            next.nCtx = c
        }
        if let u = UInt32(nUbatchText.trimmingCharacters(in: .whitespaces)), LlamaEmbedder.Config.ubatchRange.contains(u) {
            next.nUbatch = u
        }
        nCtxText = String(next.nCtx)
        nUbatchText = String(next.nUbatch)
        if next != config {
            config = next
            defaults.set(Int(next.nCtx), forKey: "nCtx")
            defaults.set(Int(next.nUbatch), forKey: "nUbatch")
            if let name = selectedModel, localModels.contains(where: { $0.name == name }) {
                loadFile(named: name)
            }
        }
    }

    /// Downloads the URL into Documents (unless that file already exists) and loads it.
    func downloadURL() {
        let trimmed = modelURLText.trimmingCharacters(in: .whitespacesAndNewlines)
        modelURLText = trimmed
        download(urlString: trimmed)
    }

    func redownload() {
        guard let remote = URL(string: modelURLText.trimmingCharacters(in: .whitespacesAndNewlines)) else { return }
        let local = ModelDownloader.localURL(for: remote)
        if selectedModel == local.lastPathComponent {
            engine.markLoading("re-downloading") // the old mapping is released before the file is replaced
        }
        try? FileManager.default.removeItem(at: local)
        refreshModels()
        download(urlString: remote.absoluteString)
    }

    /// Picker selection: load a GGUF that is already in Documents.
    func select(_ name: String) {
        guard !name.isEmpty, localModels.contains(where: { $0.name == name }) else { return }
        downloader.cancel()
        downloadingURL = nil
        downloadProgress = nil
        loadFile(named: name)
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

    private func download(urlString: String) {
        guard let remote = URL(string: urlString), let scheme = remote.scheme?.lowercased(),
              scheme == "https" || scheme == "http" else {
            status = "invalid model URL"
            engine.markFailed("invalid model URL")
            return
        }
        defaults.set(urlString, forKey: "modelURL")
        let local = ModelDownloader.localURL(for: remote)
        if FileManager.default.fileExists(atPath: local.path) {
            downloader.cancel()
            downloadingURL = nil
            downloadProgress = nil
            loadFile(named: local.lastPathComponent)
            return
        }
        downloadingURL = urlString
        status = "downloading \(local.lastPathComponent)"
        if !engine.isReady { engine.markLoading("downloading") } // keep serving the current model meanwhile
        downloadProgress = 0
        downloader.download(remote, progress: { [weak self] p in
            self?.downloadProgress = p
        }, completion: { [weak self] result in
            guard let self, self.downloadingURL == urlString else { return }
            self.downloadingURL = nil
            self.downloadProgress = nil
            switch result {
            case .success(let file):
                self.refreshModels()
                self.loadFile(named: file.lastPathComponent)
            case .failure(let error):
                self.status = "download failed: \(error.localizedDescription)"
                if !self.engine.isReady { self.engine.markFailed("download failed") }
            }
        })
    }

    private func loadFile(named name: String) {
        let file = ModelDownloader.modelsDirectory.appendingPathComponent(name)
        loadGeneration += 1
        let generation = loadGeneration
        selectedModel = name
        defaults.set(name, forKey: "selectedModel")
        defaults.set(name, forKey: "pendingLoad") // cleared when the load returns; survives a jetsam kill
        status = "loading \(name)"
        modelName = name
        modelInfo = ""
        engine.load(url: file, config: config, skipMemoryCheck: skipMemoryCheck) { [weak self] state in
            Task { @MainActor in
                guard let self else { return }
                self.defaults.removeObject(forKey: "pendingLoad")
                self.refreshMemory()
                self.refreshBackend()
                guard generation == self.loadGeneration else { return }
                switch state {
                case .ready(let info):
                    self.status = "ready"
                    self.modelInfo = info
                case .failed(let why):
                    self.status = "load failed: \(why)"
                default:
                    break
                }
            }
        }
    }
}
