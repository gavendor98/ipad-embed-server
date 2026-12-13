import Foundation
import SwiftUI
import UIKit

/// What the screen shows and edits for one model slot (embedder or reranker).
struct SlotStatus {
    var urlText: String
    var nCtxText: String
    var nUbatchText: String
    var status = "-"
    var downloadProgress: Double?
    var modelName = "-"
    var modelInfo = ""
    var selected: String?
    var backendLine = "none"
    var requests = 0
    var lastLatencyMs: Double?
}

@MainActor
final class AppState: ObservableObject {
    static let defaultModelURL = "https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q8_0.gguf"
    /// Qwen3-Reranker-4B Q4_K_M converted with llama.cpp's reranker support (qwen3.pooling_type = 4, cls.output
    /// yes/no rows, tokenizer.chat_template.rerank). Qwen publishes no reranker GGUF, and older conversions
    /// (e.g. mradermacher) lack the rank head. Q4_K_M, not Q8_0: next to the Q8_0 embedder a second 4.28 GB file
    /// pushes Metal past the iPad's GPU working set (8 GiB on the 12 GB M5), and every rerank then scores 0.5.
    static let defaultRerankerURL = "https://huggingface.co/gorse-io/Qwen3-Reranker-4B-GGUF/resolve/main/Qwen3-Reranker-4B-Q4_K_M.gguf"
    /// v0.3.0's default, replaced in the URL field at launch.
    static let oldDefaultRerankerURL = "https://huggingface.co/gorse-io/Qwen3-Reranker-4B-GGUF/resolve/main/Qwen3-Reranker-4B-Q8_0.gguf"
    static let defaultPort: UInt16 = 5006

    @Published var embed: SlotStatus
    @Published var rerank: SlotStatus
    @Published var portText: String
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
    @Published private(set) var listenerStatus = "stopped"
    @Published private(set) var ipAddress = "-"
    @Published private(set) var port: UInt16
    @Published private(set) var localModels: [LocalModel] = []
    @Published private(set) var memoryLine = "-"
    @Published private(set) var keepAliveStatus = "off"
    let entitlementLine = EntitlementReport.current.summaryLine

    let engine: EmbeddingEngine
    let reranker: EmbeddingEngine
    private let router: APIRouter
    private let keepAlive = BackgroundKeepAlive()
    private var server: HTTPServer?
    private var started = false
    private var lifecycleObservers: [NSObjectProtocol] = []
    private var switchTask: UIBackgroundTaskIdentifier = .invalid
    private var pendingSwitches = 0

    /// Per-slot plumbing: each slot downloads and loads independently.
    private final class Slot {
        let engine: EmbeddingEngine
        let downloader = ModelDownloader()
        var downloadingURL: String?
        var loadGeneration = 0
        var config: LlamaEmbedder.Config
        init(engine: EmbeddingEngine, config: LlamaEmbedder.Config) {
            self.engine = engine
            self.config = config
        }
    }
    private let embedSlot: Slot
    private let rerankSlot: Slot

    private let defaults = UserDefaults.standard

    /// UserDefaults key of a per-slot setting: the v0.2 keys for the embedder, "reranker.<key>" for the reranker.
    private static func key(_ base: String, _ kind: ModelKind) -> String {
        kind == .embedding ? base : "reranker.\(base)"
    }

    private static func savedConfig(_ defaults: UserDefaults, _ kind: ModelKind) -> LlamaEmbedder.Config {
        var config = LlamaEmbedder.Config.defaults(for: kind)
        let savedCtx = defaults.integer(forKey: key("nCtx", kind))
        if LlamaEmbedder.Config.ctxRange.contains(UInt32(clamping: savedCtx)) { config.nCtx = UInt32(savedCtx) }
        let savedUbatch = defaults.integer(forKey: key("nUbatch", kind))
        if LlamaEmbedder.Config.ubatchRange.contains(UInt32(clamping: savedUbatch)) { config.nUbatch = UInt32(savedUbatch) }
        return config
    }

    init() {
        let savedPort = defaults.integer(forKey: "port")
        let port = (1...65535).contains(savedPort) ? UInt16(savedPort) : AppState.defaultPort
        let embedConfig = AppState.savedConfig(defaults, .embedding)
        let rerankConfig = AppState.savedConfig(defaults, .rerank)
        let engine = EmbeddingEngine(kind: .embedding)
        let reranker = EmbeddingEngine(kind: .rerank)
        engine.peer = reranker // the memory check before each load covers both models
        reranker.peer = engine
        self.engine = engine
        self.reranker = reranker
        embedSlot = Slot(engine: engine, config: embedConfig)
        rerankSlot = Slot(engine: reranker, config: rerankConfig)
        embed = SlotStatus(urlText: defaults.string(forKey: "modelURL") ?? AppState.defaultModelURL,
                           nCtxText: String(embedConfig.nCtx), nUbatchText: String(embedConfig.nUbatch),
                           status: "starting", selected: defaults.string(forKey: "selectedModel"))
        // A URL saved by v0.3.0 that is its default (the Q8_0 that overflows the GPU working set) moves to the new one.
        var rerankURL = defaults.string(forKey: AppState.key("modelURL", .rerank)) ?? AppState.defaultRerankerURL
        if rerankURL == AppState.oldDefaultRerankerURL { rerankURL = AppState.defaultRerankerURL }
        rerank = SlotStatus(urlText: rerankURL,
                            nCtxText: String(rerankConfig.nCtx), nUbatchText: String(rerankConfig.nUbatch),
                            status: "not loaded", selected: defaults.string(forKey: AppState.key("selectedModel", .rerank)))
        portText = String(port)
        keepAliveInBackground = defaults.bool(forKey: "keepAliveInBackground")
        skipMemoryCheck = defaults.bool(forKey: "skipMemoryCheck")
        screenOffEnabled = defaults.object(forKey: "screenOffEnabled") as? Bool ?? true
        let savedTimeout = defaults.integer(forKey: "screenOffTimeout")
        screenOffTimeout = [10, 20, 60].contains(savedTimeout) ? savedTimeout : 20
        self.port = port
        router = APIRouter(engine: engine, reranker: reranker)
        router.onServed = { [weak self] kind, ms in
            Task { @MainActor in
                self?.update(kind) {
                    $0.requests += 1
                    $0.lastLatencyMs = ms
                }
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
    /// Both slots switch, each on its own queue; the background task ends when both are done.
    private func switchBackend(background: Bool) {
        if background && switchTask == .invalid {
            switchTask = UIApplication.shared.beginBackgroundTask(withName: "backend switch") { [weak self] in
                self?.endSwitchTask()
            }
        }
        pendingSwitches += 2
        for e in [engine, reranker] {
            e.setBackground(background) { [weak self] _ in
                Task { @MainActor in
                    guard let self else { return }
                    self.refreshBackend()
                    self.refreshMemory()
                    self.pendingSwitches = max(0, self.pendingSwitches - 1)
                    if self.pendingSwitches == 0 { self.endSwitchTask() }
                }
            }
        }
    }

    private func endSwitchTask() {
        guard switchTask != .invalid else { return }
        UIApplication.shared.endBackgroundTask(switchTask)
        switchTask = .invalid
    }

    func slot(_ kind: ModelKind) -> SlotStatus {
        kind == .embedding ? embed : rerank
    }

    func update(_ kind: ModelKind, _ change: (inout SlotStatus) -> Void) {
        if kind == .embedding { change(&embed) } else { change(&rerank) }
    }

    private func runtime(_ kind: ModelKind) -> Slot {
        kind == .embedding ? embedSlot : rerankSlot
    }

    func refreshBackend() {
        for kind in [ModelKind.embedding, .rerank] {
            let e = runtime(kind).engine
            let info = e.backendInfo
            var line: String
            switch e.backend {
            case "metal": line = "metal (GPU)"
            case "cpu": line = "cpu, \(info["cpu_threads"] ?? "?") threads (background: Metal not allowed, slower)"
            default: line = "none"
            }
            if let err = info["error"] as? String { line += " · \(err)" }
            update(kind) { $0.backendLine = line }
        }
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

    /// First launch: load each slot's selected Documents model; the embedder downloads its URL if none is
    /// selected, the reranker stays empty until one is downloaded or picked in Settings. If the previous launch
    /// died while loading a slot (most likely killed for exceeding the memory limit), that slot is not retried
    /// automatically. The reranker starts only after the embedder's load returns, so the embedder (the slot
    /// v0.2 clients need) gets its memory check first and is never the one refused for lack of memory.
    private func initialLoad() {
        loadAtLaunch(.embedding) { [weak self] in self?.loadAtLaunch(.rerank) }
    }

    /// One slot of initialLoad. `then` runs once this slot's load from a file returns, or at once if the slot
    /// is not loaded from a file (failed earlier, downloading, or nothing selected).
    private func loadAtLaunch(_ kind: ModelKind, then: (() -> Void)? = nil) {
        let rt = runtime(kind)
        let pendingKey = AppState.key("pendingLoad", kind)
        if let pending = defaults.string(forKey: pendingKey) {
            defaults.removeObject(forKey: pendingKey)
            MemoryMonitor.shared.record("previous \(kind.label) load of \(pending) did not finish")
            update(kind) {
                $0.status = "the previous load of \(pending) did not finish (the app was probably killed for "
                    + "exceeding its memory limit). Pick a model in Settings to retry."
                $0.modelName = pending
            }
            rt.engine.markFailed("previous load of \(pending) did not finish")
            then?()
            return
        }
        if let name = slot(kind).selected, localModels.contains(where: { $0.name == name }) {
            loadFile(named: name, kind, then: then)
            return
        } else if kind == .embedding {
            download(urlString: embed.urlText, .embedding)
        } else {
            update(.rerank) { $0.status = "not loaded (Settings -> Reranker -> Download & load)" }
        }
        then?()
    }

    func refreshIP() {
        ipAddress = NetworkInfo.localIPv4() ?? "no Wi-Fi"
    }

    // MARK: settings

    /// Applies the port. A slot's changed n_ctx/n_ubatch reloads that slot's selected model.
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
        for kind in [ModelKind.embedding, .rerank] {
            let rt = runtime(kind)
            let s = slot(kind)
            var next = rt.config
            if let c = UInt32(s.nCtxText.trimmingCharacters(in: .whitespaces)), LlamaEmbedder.Config.ctxRange.contains(c) {
                next.nCtx = c
            }
            if let u = UInt32(s.nUbatchText.trimmingCharacters(in: .whitespaces)),
               LlamaEmbedder.Config.ubatchRange.contains(u) {
                next.nUbatch = u
            }
            update(kind) {
                $0.nCtxText = String(next.nCtx)
                $0.nUbatchText = String(next.nUbatch)
            }
            guard next != rt.config else { continue }
            rt.config = next
            defaults.set(Int(next.nCtx), forKey: AppState.key("nCtx", kind))
            defaults.set(Int(next.nUbatch), forKey: AppState.key("nUbatch", kind))
            if let name = s.selected, localModels.contains(where: { $0.name == name }) {
                loadFile(named: name, kind)
            }
        }
    }

    /// Downloads the slot's URL into Documents (unless that file already exists) and loads it.
    func downloadURL(_ kind: ModelKind) {
        let trimmed = slot(kind).urlText.trimmingCharacters(in: .whitespacesAndNewlines)
        update(kind) { $0.urlText = trimmed }
        download(urlString: trimmed, kind)
    }

    func redownload(_ kind: ModelKind) {
        guard let remote = URL(string: slot(kind).urlText.trimmingCharacters(in: .whitespacesAndNewlines)) else { return }
        let local = ModelDownloader.localURL(for: remote)
        for k in [ModelKind.embedding, .rerank] where slot(k).selected == local.lastPathComponent {
            runtime(k).engine.markLoading("re-downloading") // the old mapping is released before the file is replaced
        }
        try? FileManager.default.removeItem(at: local)
        refreshModels()
        download(urlString: remote.absoluteString, kind)
    }

    /// Picker selection: load a GGUF that is already in Documents into the slot.
    func select(_ name: String, _ kind: ModelKind) {
        guard !name.isEmpty, localModels.contains(where: { $0.name == name }) else { return }
        let rt = runtime(kind)
        rt.downloader.cancel()
        rt.downloadingURL = nil
        update(kind) { $0.downloadProgress = nil }
        loadFile(named: name, kind)
    }

    /// Frees the slot's model (its memory is then available to the other slot) and forgets the selection, so
    /// the next launch does not load it either.
    func unload(_ kind: ModelKind) {
        let rt = runtime(kind)
        rt.downloader.cancel()
        rt.downloadingURL = nil
        rt.loadGeneration += 1
        defaults.removeObject(forKey: AppState.key("selectedModel", kind))
        defaults.removeObject(forKey: AppState.key("pendingLoad", kind)) // a superseded load no longer clears it
        update(kind) {
            $0.downloadProgress = nil
            $0.selected = nil
            $0.status = "unloading"
            $0.modelName = "-"
            $0.modelInfo = ""
        }
        rt.engine.unload { [weak self] in
            Task { @MainActor in
                self?.update(kind) { $0.status = "not loaded" }
                self?.refreshBackend()
                self?.refreshMemory()
            }
        }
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

    private func download(urlString: String, _ kind: ModelKind) {
        let rt = runtime(kind)
        guard let remote = URL(string: urlString), let scheme = remote.scheme?.lowercased(),
              scheme == "https" || scheme == "http" else {
            update(kind) { $0.status = "invalid model URL" }
            if !rt.engine.isReady { rt.engine.markFailed("invalid model URL") }
            return
        }
        defaults.set(urlString, forKey: AppState.key("modelURL", kind))
        let local = ModelDownloader.localURL(for: remote)
        if FileManager.default.fileExists(atPath: local.path) {
            rt.downloader.cancel()
            rt.downloadingURL = nil
            update(kind) { $0.downloadProgress = nil }
            loadFile(named: local.lastPathComponent, kind)
            return
        }
        rt.downloadingURL = urlString
        update(kind) {
            $0.status = "downloading \(local.lastPathComponent)"
            $0.downloadProgress = 0
        }
        if !rt.engine.isReady { rt.engine.markLoading("downloading") } // keep serving the current model meanwhile
        rt.downloader.download(remote, progress: { [weak self] p in
            self?.update(kind) { $0.downloadProgress = p }
        }, completion: { [weak self] result in
            guard let self, rt.downloadingURL == urlString else { return }
            rt.downloadingURL = nil
            self.update(kind) { $0.downloadProgress = nil }
            switch result {
            // A re-download marked every slot using this file as loading: reload or fail those too.
            let others = [ModelKind.embedding, .rerank].filter {
                $0 != kind && self.slot($0).selected == local.lastPathComponent
            }
            switch result {
            case .success(let file):
                self.refreshModels()
                self.loadFile(named: file.lastPathComponent, kind)
                for k in others { self.loadFile(named: file.lastPathComponent, k) }
            case .failure(let error):
                self.update(kind) { $0.status = "download failed: \(error.localizedDescription)" }
                if !rt.engine.isReady { rt.engine.markFailed("download failed") }
                for k in others where !self.runtime(k).engine.isReady {
                    self.update(k) { $0.status = "re-download failed: \(error.localizedDescription)" }
                    self.runtime(k).engine.markFailed("download failed")
                }
            }
        })
    }

    /// `then` runs once this load returns (also when a newer load superseded it).
    private func loadFile(named name: String, _ kind: ModelKind, then: (() -> Void)? = nil) {
        let rt = runtime(kind)
        let file = ModelDownloader.modelsDirectory.appendingPathComponent(name)
        rt.loadGeneration += 1
        let generation = rt.loadGeneration
        let pendingKey = AppState.key("pendingLoad", kind)
        defaults.set(name, forKey: AppState.key("selectedModel", kind))
        defaults.set(name, forKey: pendingKey) // cleared when the load returns; survives a jetsam kill
        update(kind) {
            $0.selected = name
            $0.status = "loading \(name)"
            $0.modelName = name
            $0.modelInfo = ""
        }
        rt.engine.load(url: file, config: rt.config, skipMemoryCheck: skipMemoryCheck) { [weak self] state in
            Task { @MainActor in
                guard let self else { return }
                self.refreshMemory()
                self.refreshBackend()
                then?()
                // A newer load (or unload) owns pendingLoad now: clearing it here would hide that load's crash.
                guard generation == rt.loadGeneration else { return }
                self.defaults.removeObject(forKey: pendingKey)
                switch state {
                case .ready(let info):
                    self.update(kind) {
                        $0.status = "ready"
                        $0.modelInfo = info
                    }
                case .failed(let why):
                    self.update(kind) { $0.status = "load failed: \(why)" }
                default:
                    break
                }
            }
        }
    }
}
