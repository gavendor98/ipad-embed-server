import SwiftUI
import UIKit

struct ContentView: View {
    @EnvironmentObject var state: AppState
    @State private var showSettings = false
    @State private var dim = true
    @FocusState private var editing: Bool
    @Environment(\.scenePhase) private var scenePhase
    @State private var asleep = false
    @State private var lastTouch = Date()
    @State private var shiftStep = 0
    @State private var userBrightness: CGFloat?

    private let tick = Timer.publish(every: 1, on: .main, in: .common).autoconnect()
    // Pixel-shift offsets in points, advanced every 60 s while the stats are visible.
    private static let shifts: [CGSize] = [
        CGSize(width: 0, height: 0), CGSize(width: 12, height: 6), CGSize(width: 0, height: 12),
        CGSize(width: -12, height: 6), CGSize(width: -6, height: -6), CGSize(width: 6, height: -10),
    ]

    private let ipTimer = Timer.publish(every: 30, on: .main, in: .common).autoconnect()
    private let memoryTimer = Timer.publish(every: 2, on: .main, in: .common).autoconnect()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if asleep {
                // Pure #000, no content: OLED pixels are off. Any tap wakes the stats.
                Color.black.ignoresSafeArea()
                    .contentShape(Rectangle())
                    .onTapGesture { wake() }
            } else {
            VStack(alignment: .leading, spacing: 18) {
                Text("\(state.ipAddress):\(String(state.port))")
                    .font(.system(size: 64, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Color(white: 0.75))
                    .minimumScaleFactor(0.4)
                    .lineLimit(1)
                row("listener", state.listenerStatus)
                slotRows("embedder", state.embed)
                slotRows("reranker", state.rerank)
                row("memory", state.memoryLine)
                row("entitlements", state.entitlementLine)
                row("background", state.keepAliveStatus)

                Spacer()

                if showSettings { ScrollView { settings }.frame(maxHeight: 560) }

                HStack(spacing: 24) {
                    Button(showSettings ? "Hide settings" : "Settings") { showSettings.toggle() }
                    Toggle("Dim screen", isOn: $dim)
                        .fixedSize()
                }
                .foregroundStyle(Color(white: 0.45))
                .tint(Color(white: 0.35))
            }
            .padding(40)
            .offset(Self.shifts[shiftStep % Self.shifts.count])
            .simultaneousGesture(DragGesture(minimumDistance: 0).onChanged { _ in lastTouch = Date() })
            }
        }
        .statusBarHidden(true)
        .persistentSystemOverlays(.hidden)
        .onAppear {
            userBrightness = currentScreen?.brightness
            applyBrightness()
        }
        .onChange(of: dim) { _, _ in applyBrightness() }
        .onChange(of: asleep) { _, _ in applyBrightness() }
        .onChange(of: state.screenOffEnabled) { _, on in
            if !on { wake() }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                userBrightness = userBrightness ?? currentScreen?.brightness
                wake()
            } else {
                // Restore the user's brightness when leaving the app.
                if let b = userBrightness { currentScreen?.brightness = b }
            }
        }
        .onReceive(tick) { _ in
            guard !asleep else { return }
            shiftStep = Int(Date().timeIntervalSince1970 / 60) % Self.shifts.count
            if state.screenOffEnabled, !editing,
               Date().timeIntervalSince(lastTouch) >= Double(state.screenOffTimeout) {
                showSettings = false
                asleep = true
            }
        }
        .onReceive(ipTimer) { _ in state.refreshIP() }
        .onReceive(memoryTimer) { _ in state.refreshMemory() }
    }

    /// Status rows of one slot: name and state, load summary (footprint), backend, download progress, requests.
    @ViewBuilder
    private func slotRows(_ label: String, _ s: SlotStatus) -> some View {
        row(label, "\(s.modelName) · \(s.status)")
        if !s.modelInfo.isEmpty { row("", s.modelInfo) }
        row("", "backend \(s.backendLine)")
        if let p = s.downloadProgress {
            ProgressView(value: p) {
                Text(String(format: "downloading %.1f%%", p * 100))
                    .foregroundStyle(Color(white: 0.5))
            }
            .tint(Color(white: 0.5))
        }
        row("", "requests \(s.requests) · last latency "
            + (s.lastLatencyMs.map { String(format: "%.0f ms", $0) } ?? "-"))
    }

    private func slotText(_ kind: ModelKind, _ field: WritableKeyPath<SlotStatus, String>) -> Binding<String> {
        Binding(get: { state.slot(kind)[keyPath: field] }, set: { v in state.update(kind) { $0[keyPath: field] = v } })
    }

    /// Picker, URL download and n_ctx/n_ubatch of one slot.
    @ViewBuilder
    private func slotSettings(_ kind: ModelKind) -> some View {
        let s = state.slot(kind)
        let title = kind == .embedding
            ? "Embedder (must match the client's index)"
            : "Reranker (POST /v1/rerank; needs a GGUF with a rerank head, see README)"
        Text(title).foregroundStyle(Color(white: 0.7))
        HStack {
            Picker(kind.label, selection: Binding(get: { s.selected ?? "" }, set: { state.select($0, kind) })) {
                if s.selected == nil || !state.localModels.contains(where: { $0.name == s.selected }) {
                    Text(state.localModels.isEmpty ? "no .gguf in Documents" : "choose a model").tag(s.selected ?? "")
                }
                ForEach(state.localModels) { m in
                    Text("\(m.name)  \(gib(m.bytes))").tag(m.name)
                }
            }
            .pickerStyle(.menu)
            Spacer()
            if kind == .rerank { Button("Unload") { state.unload(kind) } }
        }
        TextField("https://huggingface.co/.../model.gguf", text: slotText(kind, \.urlText))
            .textInputAutocapitalization(.never)
            .autocorrectionDisabled()
            .keyboardType(.URL)
            .focused($editing)
            .textFieldStyle(.roundedBorder)
        HStack {
            Text("n_ctx").foregroundStyle(Color(white: 0.5))
            numberField(kind == .rerank ? "2048" : "1024", slotText(kind, \.nCtxText))
            Text("n_ubatch").foregroundStyle(Color(white: 0.5))
            numberField("512", slotText(kind, \.nUbatchText))
            Spacer()
            Button("Re-download") { state.redownload(kind) }
            Button("Download & load") {
                editing = false
                state.downloadURL(kind)
            }
            .buttonStyle(.bordered)
        }
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Models: .gguf files in this app's Documents folder (Files → On My iPad → Embed Server), or a URL to download there")
                    .foregroundStyle(Color(white: 0.5))
                Spacer()
                Button("Rescan") { state.refreshModels() }
            }
            slotSettings(.embedding)
            slotSettings(.rerank)
            HStack {
                Text("Port").foregroundStyle(Color(white: 0.5))
                numberField("5006", $state.portText)
                Text("(Apply also reloads a model whose n_ctx/n_ubatch changed)").foregroundStyle(Color(white: 0.5))
                Spacer()
                Button("Apply") {
                    editing = false
                    state.apply()
                }
                .buttonStyle(.bordered)
            }
            Toggle("Screen off: pure black after no touch (OLED burn-in protection)", isOn: $state.screenOffEnabled)
            Picker("Screen off after", selection: $state.screenOffTimeout) {
                Text("10 s").tag(10)
                Text("20 s").tag(20)
                Text("60 s").tag(60)
            }
            .pickerStyle(.segmented)
            .disabled(!state.screenOffEnabled)
            Toggle("Keep running in background (silent audio, uses more battery)", isOn: $state.keepAliveInBackground)
            Toggle("Skip memory check before loading (both GGUFs vs available memory - 1 GiB)", isOn: $state.skipMemoryCheck)
        }
        .font(.body.monospaced())
    }

    private func numberField(_ placeholder: String, _ text: Binding<String>) -> some View {
        TextField(placeholder, text: text)
            .keyboardType(.numberPad)
            .focused($editing)
            .textFieldStyle(.roundedBorder)
            .frame(width: 110)
    }

    private func row(_ label: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 16) {
            Text(label)
                .frame(width: 140, alignment: .leading)
                .foregroundStyle(Color(white: 0.4))
            Text(value)
                .foregroundStyle(Color(white: 0.65))
                .textSelection(.enabled)
        }
        .font(.system(size: 20, design: .monospaced))
    }

    private var currentScreen: UIScreen? {
        UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first?.screen
    }

    private func wake() {
        lastTouch = Date()
        asleep = false
        applyBrightness()
    }

    private func applyBrightness() {
        currentScreen?.brightness = asleep ? 0 : (dim ? 0.05 : 0.5)
    }
}
