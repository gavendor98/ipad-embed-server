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
                row("status", state.status)
                row("listener", state.listenerStatus)
                row("model", state.modelName)
                if !state.modelInfo.isEmpty { row("", state.modelInfo) }
                row("backend", state.backendLine)
                if let p = state.downloadProgress {
                    ProgressView(value: p) {
                        Text(String(format: "downloading %.1f%%", p * 100))
                            .foregroundStyle(Color(white: 0.5))
                    }
                    .tint(Color(white: 0.5))
                }
                row("requests", String(state.requestsServed))
                row("last latency", state.lastLatencyMs.map { String(format: "%.0f ms", $0) } ?? "-")
                row("memory", state.memoryLine)
                row("entitlements", state.entitlementLine)
                row("background", state.keepAliveStatus)

                Spacer()

                if showSettings { ScrollView { settings }.frame(maxHeight: 420) }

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

    private var modelSelection: Binding<String> {
        Binding(get: { state.selectedModel ?? "" }, set: { state.select($0) })
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Model (.gguf files in this app's Documents folder, see Files → On My iPad → Embed Server)")
                .foregroundStyle(Color(white: 0.5))
            HStack {
                Picker("Model", selection: modelSelection) {
                    if state.selectedModel == nil || !state.localModels.contains(where: { $0.name == state.selectedModel }) {
                        Text(state.localModels.isEmpty ? "no .gguf in Documents" : "choose a model").tag(state.selectedModel ?? "")
                    }
                    ForEach(state.localModels) { m in
                        Text("\(m.name)  \(gib(m.bytes))").tag(m.name)
                    }
                }
                .pickerStyle(.menu)
                Spacer()
                Button("Rescan") { state.refreshModels() }
            }
            Text("Or download a GGUF URL into Documents (must match the client's index)")
                .foregroundStyle(Color(white: 0.5))
            TextField("https://huggingface.co/.../model.gguf", text: $state.modelURLText)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .keyboardType(.URL)
                .focused($editing)
                .textFieldStyle(.roundedBorder)
            HStack {
                Spacer()
                Button("Re-download") { state.redownload() }
                Button("Download & load") {
                    editing = false
                    state.downloadURL()
                }
                .buttonStyle(.bordered)
            }
            HStack {
                Text("Port").foregroundStyle(Color(white: 0.5))
                numberField("5006", $state.portText)
                Text("n_ctx").foregroundStyle(Color(white: 0.5))
                numberField("1024", $state.nCtxText)
                Text("n_ubatch").foregroundStyle(Color(white: 0.5))
                numberField("512", $state.nUbatchText)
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
            Toggle("Skip memory check before loading (GGUF size vs available memory - 1 GiB)", isOn: $state.skipMemoryCheck)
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
