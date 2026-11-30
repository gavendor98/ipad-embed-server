import AVFoundation
import Foundation

/// Optional "keep running in background": plays silence through AVAudioEngine with the .playback category
/// (Info.plist UIBackgroundModes = audio), so iOS does not suspend the process and the HTTP listener keeps
/// answering while another app is in front. Costs battery (the audio hardware stays awake), so it is off by
/// default. Under system-wide memory pressure a background app is still killed before foreground apps.
@MainActor
final class BackgroundKeepAlive {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 1)
    private var configured = false
    private var observers: [NSObjectProtocol] = []
    private(set) var isRunning = false
    private var wanted = false
    var onChange: ((String) -> Void)?

    func start() {
        wanted = true
        guard !isRunning, let format else { return }
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .default, options: [.mixWithOthers])
            try session.setActive(true)
            if !configured {
                engine.attach(player)
                engine.connect(player, to: engine.mainMixerNode, format: format)
                configured = true
                observe()
            }
            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 44_100) else {
                onChange?("failed: no audio buffer")
                return
            }
            buffer.frameLength = buffer.frameCapacity
            if let channels = buffer.floatChannelData {
                channels[0].initialize(repeating: 0, count: Int(buffer.frameLength))
            }
            if !engine.isRunning { try engine.start() }
            player.scheduleBuffer(buffer, at: nil, options: .loops)
            player.play()
            isRunning = true
            onChange?("on (silent audio)")
        } catch {
            isRunning = false
            onChange?("failed: \(error.localizedDescription)")
        }
    }

    func stop() {
        wanted = false
        guard isRunning else { onChange?("off"); return }
        player.stop()
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        isRunning = false
        onChange?("off")
    }

    private func restartIfWanted(_ reason: String) {
        player.stop()
        engine.stop()
        isRunning = false
        guard wanted else { return }
        onChange?("restarting (\(reason))")
        start()
    }

    private func observe() {
        let nc = NotificationCenter.default
        observers.append(nc.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) { [weak self] note in
            let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            let ended = raw.flatMap(AVAudioSession.InterruptionType.init(rawValue:)) == .ended
            Task { @MainActor in
                guard let self else { return }
                if ended {
                    self.restartIfWanted("interruption ended")
                } else {
                    self.isRunning = false
                    self.onChange?("interrupted by another audio app")
                }
            }
        })
        observers.append(nc.addObserver(forName: AVAudioSession.mediaServicesWereResetNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.restartIfWanted("media services reset") }
        })
        observers.append(nc.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.restartIfWanted("audio route changed") }
        })
    }
}
