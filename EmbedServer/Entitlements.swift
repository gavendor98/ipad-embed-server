import Foundation
import Darwin

/// Which memory entitlements this install really has, from three sources:
///  - runtime: SecTaskCopyValueForEntitlement on our own task (what the OS validated at launch; private API
///    loaded with dlsym, so it is reported as unavailable if the symbols are missing),
///  - binary: the entitlements blob in the main executable's code signature (what the signer embedded),
///  - profile: Entitlements in embedded.mobileprovision (what Apple's portal allowed for this App ID).
/// AltStore/SideStore sign with the intersection of the IPA's entitlements and the profile's, so an
/// entitlement the App ID lacks is silently dropped rather than failing the install.
struct EntitlementReport {
    static let watched = [
        "com.apple.developer.kernel.increased-memory-limit",
        "com.apple.developer.kernel.extended-virtual-addressing",
    ]
    static let current = EntitlementReport()

    let runtime: [String: Any]?
    let binary: [String: Any]?
    let profile: [String: Any]?
    let profileInfo: [String: Any]

    init() {
        runtime = EntitlementReport.readRuntime()
        binary = EntitlementReport.readBinary()
        let p = EntitlementReport.readProfile()
        profile = p.entitlements
        profileInfo = p.info
    }

    /// Value used for the summary: runtime when available, otherwise the code signature.
    func has(_ key: String) -> Bool? {
        if let runtime { return (runtime[key] as? Bool) ?? false }
        if let binary { return (binary[key] as? Bool) ?? false }
        return nil
    }

    /// Short key -> true/false/null, for /health.
    var effective: [String: Any] {
        var out: [String: Any] = [:]
        for key in EntitlementReport.watched {
            out[EntitlementReport.shortName(key)] = has(key).map { $0 as Any } ?? NSNull()
        }
        out["source"] = runtime != nil ? "runtime" : (binary != nil ? "code_signature" : "unknown")
        return out
    }

    var json: [String: Any] {
        func pick(_ dict: [String: Any]?) -> Any {
            guard let dict else { return NSNull() }
            var out: [String: Any] = [:]
            for key in EntitlementReport.watched {
                out[EntitlementReport.shortName(key)] = dict[key].map(EntitlementReport.jsonSafe) ?? false
            }
            return out
        }
        return [
            "effective": effective,
            "runtime": pick(runtime),
            "code_signature": pick(binary),
            "provisioning_profile": pick(profile),
            "provisioning_profile_info": profileInfo,
            "code_signature_all": binary.map(EntitlementReport.jsonSafe) ?? NSNull(),
            "provisioning_profile_all": profile.map(EntitlementReport.jsonSafe) ?? NSNull(),
        ]
    }

    /// One line for the screen.
    var summaryLine: String {
        EntitlementReport.watched.map { key in
            let v = has(key).map { $0 ? "yes" : "no" } ?? "?"
            let p = profile.map { (($0[key] as? Bool) ?? false) ? "yes" : "no" } ?? "none"
            return "\(EntitlementReport.shortName(key)): \(v) (profile \(p))"
        }.joined(separator: " · ")
    }

    static func shortName(_ key: String) -> String {
        key.replacingOccurrences(of: "com.apple.developer.kernel.", with: "")
    }

    // MARK: sources

    private static func readRuntime() -> [String: Any]? {
        typealias CreateFromSelf = @convention(c) (UnsafeRawPointer?) -> UnsafeMutableRawPointer?
        typealias CopyValue = @convention(c) (UnsafeMutableRawPointer, UnsafeRawPointer, UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer?
        guard let handle = dlopen("/System/Library/Frameworks/Security.framework/Security", RTLD_NOW),
              let createSym = dlsym(handle, "SecTaskCreateFromSelf"),
              let copySym = dlsym(handle, "SecTaskCopyValueForEntitlement") else { return nil }
        let create = unsafeBitCast(createSym, to: CreateFromSelf.self)
        let copy = unsafeBitCast(copySym, to: CopyValue.self)
        guard let task = create(nil) else { return nil }
        defer { Unmanaged<AnyObject>.fromOpaque(task).release() }
        var out: [String: Any] = [:]
        for key in watched {
            let cfKey = key as CFString
            let value = withExtendedLifetime(cfKey) {
                copy(task, UnsafeRawPointer(Unmanaged.passUnretained(cfKey).toOpaque()), nil)
            }
            if let value {
                out[key] = Unmanaged<AnyObject>.fromOpaque(value).takeRetainedValue()
            }
        }
        return out
    }

    private static func readProfile() -> (entitlements: [String: Any]?, info: [String: Any]) {
        guard let url = Bundle.main.url(forResource: "embedded", withExtension: "mobileprovision"),
              let data = try? Data(contentsOf: url) else {
            return (nil, ["present": false])
        }
        guard let start = data.range(of: Data("<?xml".utf8)),
              let end = data.range(of: Data("</plist>".utf8), in: start.lowerBound..<data.endIndex),
              let plist = (try? PropertyListSerialization.propertyList(
                  from: data.subdata(in: start.lowerBound..<end.upperBound), format: nil)) as? [String: Any] else {
            return (nil, ["present": true, "error": "could not parse embedded.mobileprovision"])
        }
        var info: [String: Any] = ["present": true]
        for key in ["Name", "AppIDName", "TeamName"] {
            if let v = plist[key] as? String { info[key] = v }
        }
        if let team = (plist["TeamIdentifier"] as? [String])?.first { info["TeamIdentifier"] = team }
        if let exp = plist["ExpirationDate"] as? Date { info["ExpirationDate"] = MemorySnapshot.iso.string(from: exp) }
        if let created = plist["CreationDate"] as? Date { info["CreationDate"] = MemorySnapshot.iso.string(from: created) }
        return (plist["Entitlements"] as? [String: Any], info)
    }

    /// Reads the XML entitlements blob (CSSLOT_ENTITLEMENTS) from the main executable's LC_CODE_SIGNATURE.
    private static func readBinary() -> [String: Any]? {
        guard let url = Bundle.main.executableURL,
              let data = try? Data(contentsOf: url, options: .alwaysMapped) else { return nil }
        return data.withUnsafeBytes { raw -> [String: Any]? in
            guard let xml = entitlementsXML(raw) else { return nil }
            return (try? PropertyListSerialization.propertyList(from: xml, format: nil)) as? [String: Any]
        }
    }

    private static func be32(_ p: UnsafeRawBufferPointer, _ off: Int) -> UInt32? {
        guard off >= 0, off + 4 <= p.count else { return nil }
        return UInt32(bigEndian: p.loadUnaligned(fromByteOffset: off, as: UInt32.self))
    }

    private static func le32(_ p: UnsafeRawBufferPointer, _ off: Int) -> UInt32? {
        guard off >= 0, off + 4 <= p.count else { return nil }
        return UInt32(littleEndian: p.loadUnaligned(fromByteOffset: off, as: UInt32.self))
    }

    private static func entitlementsXML(_ p: UnsafeRawBufferPointer) -> Data? {
        var base = 0
        if be32(p, 0) == 0xcafe_babe { // fat binary: pick the arm64 slice
            guard let n = be32(p, 4), n < 32 else { return nil }
            var found = false
            for i in 0..<Int(n) {
                let o = 8 + i * 20
                if be32(p, o) == 0x0100_000c, let off = be32(p, o + 8) {
                    base = Int(off)
                    found = true
                    break
                }
            }
            if !found { return nil }
        }
        guard le32(p, base) == 0xfeed_facf, let ncmds = le32(p, base + 16), ncmds < 10_000 else { return nil }
        var off = base + 32
        for _ in 0..<Int(ncmds) {
            guard let cmd = le32(p, off), let size = le32(p, off + 4), size >= 8 else { return nil }
            if cmd == 0x1d { // LC_CODE_SIGNATURE
                guard let dataoff = le32(p, off + 8) else { return nil }
                return entitlementsBlob(p, superBlob: base + Int(dataoff))
            }
            off += Int(size)
        }
        return nil
    }

    private static func entitlementsBlob(_ p: UnsafeRawBufferPointer, superBlob sb: Int) -> Data? {
        guard be32(p, sb) == 0xfade_0cc0, let count = be32(p, sb + 8), count < 64 else { return nil }
        for i in 0..<Int(count) {
            guard let type = be32(p, sb + 12 + i * 8), let boff = be32(p, sb + 16 + i * 8) else { return nil }
            guard type == 5 else { continue } // CSSLOT_ENTITLEMENTS
            let blob = sb + Int(boff)
            guard be32(p, blob) == 0xfade_7171, let len = be32(p, blob + 4), len >= 8,
                  blob + Int(len) <= p.count, let baseAddress = p.baseAddress else { return nil }
            return Data(bytes: baseAddress + blob + 8, count: Int(len) - 8)
        }
        return nil
    }

    /// Converts plist values (Date, Data, nested containers) into JSONSerialization-safe values.
    static func jsonSafe(_ value: Any) -> Any {
        switch value {
        case let d as [String: Any]: return d.mapValues(jsonSafe)
        case let a as [Any]: return a.map(jsonSafe)
        case let s as String: return s
        case let n as NSNumber: return n
        case let date as Date: return MemorySnapshot.iso.string(from: date)
        case let data as Data: return data.base64EncodedString()
        default: return String(describing: value)
        }
    }
}
