// Registers through the MStar SERDB debug port (I2C 0x59), with the MCU left running.
//
// The recipe is the vendor one for MST9U, MediaTek's AEON R2 monitor scaler
// (LG's updater as reproduced in shinyquagsire23/lg_display_manager, and
// VLI's MStarISPTool as read in niklas389/dough-monitor-tools):
// - Sync by writing "SERDB" (reads then turn from 0xFF to 0x00).
// - Select the channel: 0x80-0x85 clear/set bits 0-2. Channel 3 reaches every
//   register, PM and non-PM, by its full number (measured below).
// - Send 0x53 (4-byte addresses), 0x7F (use the channel config), 0x35
//   (use the bus) and 0x71 (reshape).
// - A read is `10` and the register number as 4 big-endian bytes, then a
//   read transfer. A write is the same frame with the byte after the address
//   (MST9U's Write4ByteReg).
// - Leave with 0x34 (release the bus) and 0x45 (exit; the chip NAKs it).
//
// Measured on the HP M27f, MCU running:
// - PM 0x2D38 reads 0x6000, the flash base the bootloader writes.
// - Non-PM 0x172010-14 reads 0x5555 and 0x17212A on reads 0x03F0, the
//   values the firmware writes there.
// - The OSD's 0x101C04/06 read 1920 and 1080.
// - Channel 4 ("non-PM" in the docs) reads one repeated byte or zeros on
//   this chip.
//
// Never send more than the 5-byte address to read: bytes after it are data, a
// write. 0x51 instead of 0x53 means 2-byte addresses, and then a 4-byte frame
// writes. So no frame is sent unless the bridge took every byte of the setup.
import Foundation

let EVERY_REGISTER = 3  // the channel that reaches them all

struct Registers {
    let bus: Bus
    var say: (String) -> Void = { print($0) }

    private let port: UInt32 = 0x59
    private let ACCESS: UInt8 = 0x10, READ: UInt8 = 0x11  // READ is flashrom's read command
    private let pace: UInt32 = 10_000

    init(bus: Bus) { self.bus = bus }

    private func send(_ bytes: [UInt8]) -> Bool {
        defer { bus.pause(pace) }
        return bus.write(port, bytes)
    }

    /// Open the port on `channel`, do `body`, and leave it however it ends.
    func session<T>(channel: Int = EVERY_REGISTER, _ body: () throws -> T) throws -> T {
        defer { close() }
        try open(channel)
        return try body()
    }

    /// A sync is refused while the bridge is still open from a session that never left (a run killed
    /// midway), so on a refusal leave first and sync again (as mstar-isp does for ISP).
    private func open(_ channel: Int) throws {
        let sync = Array("SERDB".utf8)
        if !send(sync) {
            close()
            guard send(sync) else { throw Failure("SERDB sync refused") }
        }
        var setup: [UInt8] = []
        for bit in 0..<3 {  // the channel's three bits, each its own byte
            let on = (channel >> bit) & 1
            setup.append(UInt8(0x80 + 2 * bit + on))
        }
        setup += [0x53, 0x7F, 0x35, 0x71]
        for byte in setup where !send([byte]) {
            throw Failure(String(format: "SERDB setup refused at byte 0x%02X: no register was read or written", byte))
        }
    }

    /// The answers say nothing: the chip NAKs the exit.
    private func close() { for byte: UInt8 in [0x34, 0x45] { _ = send([byte]) } }

    private func frame(_ register: UInt32) -> [UInt8] {
        [ACCESS] + [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: register >> UInt32($0)) }
    }

    /// `count` bytes from `register`. Only inside a session, as `write`.
    func read(_ register: UInt32, _ count: Int) -> [UInt8]? {
        guard send(frame(register)) else { return nil }
        defer { bus.pause(pace) }
        return bus.read(port, sending: READ, count)
    }

    private func write(_ register: UInt32, _ value: UInt8) -> Bool { send(frame(register) + [value]) }

    /// One line of output: `python -m hp_m27f worlds answer` finds the answers by this form.
    static func line(_ register: UInt32, _ bytes: [UInt8]?) -> String {
        String(format: "0x%06X: ", register) + (bytes.map { hexBytes($0).lowercased() } ?? "failed")
    }

    /// Carry out `steps` in one session. Stops at the first that fails.
    func run(_ steps: [Step]) throws {
        try session { for step in steps { try carryOut(step) } }
    }

    private func carryOut(_ step: Step) throws {
        let reg = step.register, failed = Failure("failed: \(step.line)")
        switch step.action {
        case .write(let value):
            guard write(reg, value) else { throw failed }
            say(step.line)
        case .modify(let value, let mask):
            guard let old = read(reg, 1)?.first else { throw failed }
            let new = (old & ~mask) | (value & mask)
            guard write(reg, new) else { throw failed }
            say("\(step.line)   (" + String(format: "%02x -> %02x", old, new) + ")")
        case .read(let count):
            let bytes = read(reg, count)
            say(Registers.line(reg, bytes))
            if bytes == nil { throw failed }
        case .wait(let ms):  // the on-chip stub's "done" (hp_m27f.mailbox)
            let limit = Date().addingTimeInterval(Double(ms) / 1000)
            var cleared = false
            while !cleared && Date() < limit { cleared = read(reg, 1)?.first == 0 }
            guard cleared else { throw Failure("timed out: \(step.line)") }
            say(step.line)
        }
    }
}
