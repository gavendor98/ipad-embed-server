import SwiftUI
import UIKit

struct ContentView: View {
    @EnvironmentObject var state: AppState
    @State private var showSettings = false
    @State private var dim = true
    @FocusState private var editing: Bool

    private let ipTimer = Timer.publish(every: 30, on: .main, in: .common).autoconnect()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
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
                if let p = state.downloadProgress {
                    ProgressView(value: p) {
                        Text(String(format: "downloading %.1f%%", p * 100))
                            .foregroundStyle(Color(white: 0.5))
                    }
                    .tint(Color(white: 0.5))
                }
                row("requests", String(state.requestsServed))
                row("last latency", state.lastLatencyMs.map { String(format: "%.0f ms", $0) } ?? "-")

                Spacer()

                if showSettings { settings }

                HStack(spacing: 24) {
                    Button(showSettings ? "Hide settings" : "Settings") { showSettings.toggle() }
                    Toggle("Dim screen", isOn: $dim)
                        .fixedSize()
                }
                .foregroundStyle(Color(white: 0.45))
                .tint(Color(white: 0.35))
            }
            .padding(40)
        }
        .onAppear { applyBrightness() }
        .onChange(of: dim) { _, _ in applyBrightness() }
        .onReceive(ipTimer) { _ in state.refreshIP() }
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Hugging Face GGUF URL (must match the client's index)")
                .foregroundStyle(Color(white: 0.5))
            TextField("https://huggingface.co/.../model.gguf", text: $state.modelURLText)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .keyboardType(.URL)
                .focused($editing)
                .textFieldStyle(.roundedBorder)
            HStack {
                Text("Port").foregroundStyle(Color(white: 0.5))
                TextField("5006", text: $state.portText)
                    .keyboardType(.numberPad)
                    .focused($editing)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 120)
                Spacer()
                Button("Re-download") { state.redownload() }
                Button("Apply") {
                    editing = false
                    state.apply()
                }
                .buttonStyle(.bordered)
            }
        }
        .font(.body.monospaced())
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

    private func applyBrightness() {
        let screen = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first?.screen
        screen?.brightness = dim ? 0.05 : 0.5
    }
}
