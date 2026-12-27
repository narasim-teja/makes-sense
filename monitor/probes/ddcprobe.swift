// DDC/CI probe for external displays on Apple Silicon.
// It asks each monitor what it supports and reads a few values. It never sets anything.
//   ./build.sh && bin/ddcprobe
import Foundation

let DDC: UInt32 = 0x37

func ask(_ bus: Bus, _ payload: [UInt8], replyBytes: Int) -> [UInt8]? {
    let packet = [0x51] + payload + [payload.reduce(0x6E ^ 0x51, ^)]
    for _ in 0..<3 {
        guard bus.write(DDC, packet) else { bus.pause(50_000); continue }
        bus.pause(60_000)
        if let reply = bus.read(DDC, sending: 0x51, replyBytes), reply[0] == 0x6E, reply[1] & 0x80 != 0 {
            return reply
        }
        bus.pause(50_000)
    }
    return nil
}

func readVCP(_ bus: Bus, _ code: UInt8) -> String {
    guard let r = ask(bus, [0x82, 0x01, code], replyBytes: 12), r[2] == 0x02 else { return "no reply" }
    if r[3] != 0 { return "unsupported" }
    let maxV = Int(r[6]) << 8 | Int(r[7]), cur = Int(r[8]) << 8 | Int(r[9])
    return String(format: "current 0x%04X (%d), max 0x%04X (%d)", cur, cur, maxV, maxV)
}

func capabilities(_ bus: Bus) -> String {
    var text = [UInt8]()
    while text.count < 2048 {
        let off = text.count
        guard let r = ask(bus, [0x83, 0xF3, UInt8(off >> 8), UInt8(off & 0xFF)], replyBytes: 40), r[2] == 0xE3 else { break }
        let n = Int(r[1] & 0x7F) - 3
        guard n > 0, 5 + n <= r.count else { break }  // the end, or a length the reply cannot hold
        text.append(contentsOf: r[5..<(5 + n)])
    }
    return String(decoding: text.filter { $0 != 0 }, as: UTF8.self)
}

let codes: [(UInt8, String)] = [
    (0x10, "brightness"), (0x12, "contrast"), (0x60, "input source"), (0x62, "volume"),
    (0xB6, "panel technology"), (0xC0, "hours used"), (0xC6, "application key"),
    (0xC8, "controller chip id"), (0xC9, "firmware level"), (0xDF, "VCP version"),
]

@main
enum DDCProbe {
    static func main() {
        setbuf(stdout, nil)
        forEachDisplay { bus in
            for (code, name) in codes { print(String(format: "  0x%02X %-18@ %@", code, name as NSString, readVCP(bus, code) as NSString)) }
            let caps = capabilities(bus)
            print("  capabilities: \(caps.isEmpty ? "no reply" : caps)")
        }
    }
}
