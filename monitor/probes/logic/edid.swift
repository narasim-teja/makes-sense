// Which display is meant. The name in its EDID is all that tells two monitors with
// the same scaler apart, so a tool uses a display only when exactly one has the name.
import Foundation

let EDID_CHIP: UInt32 = 0x50, EDID_BYTES = 128

/// The display the reading commands use: MSTAR_DISPLAY, or the monitor these tools were made on.
/// A command that writes takes the name as an argument and never comes here.
func displayToRead(_ environment: [String: String] = ProcessInfo.processInfo.environment) -> String {
    environment["MSTAR_DISPLAY"] ?? "HP M27f FHD"
}

/// The name in an EDID's display-name descriptor (tag 0xFC), if it has one.
func edidName(_ edid: [UInt8]) -> String? {
    guard edid.count >= EDID_BYTES else { return nil }
    for d in stride(from: 54, to: 126, by: 18) where edid[d] == 0 && edid[d + 1] == 0 && edid[d + 3] == 0xFC {
        return String(decoding: edid[(d + 5)..<(d + 18)], as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
    return nil
}

/// The name of the display on `bus`. Asked up to three times: a dropped read would hide a second
/// display with the same name.
func displayName(_ bus: Bus) -> String? {
    for _ in 1...3 {
        if let edid = bus.read(EDID_CHIP, sending: 0, EDID_BYTES) { return edidName(edid) }
        bus.pause(50_000)
    }
    return nil
}

/// The index of the one display named `wanted`. None, or more than one, is refused with a list of
/// what was found.
func onlyDisplay(named wanted: String, among names: [String?]) throws -> Int {
    let matches = names.indices.filter { names[$0] == wanted }
    if matches.count == 1 { return matches[0] }
    let why = matches.isEmpty
        ? "No external display is named \"\(wanted)\" in its EDID."
        : "\(matches.count) external displays are named \"\(wanted)\": unplug all but the one you mean."
    let found = names.map { $0.map { "  \"\($0)\"" } ?? "  one that gives no name (a monitor left in ISP gives none until its power is cut)" }
    throw Failure(([why, found.isEmpty ? "None was found." : "Found:"] + found).joined(separator: "\n"))
}
