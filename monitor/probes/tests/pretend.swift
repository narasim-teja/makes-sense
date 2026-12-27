// A pretended monitor: an MStar ISP bridge with a small SPI flash behind it, and a SERDB port, as
// logic/isp.swift and logic/registers.swift describe them. It shows that the tools keep to that
// description, not that a real monitor does.

final class PretendMonitor: Bus {
    var flash: [UInt8]
    var id: [UInt8] = [0xEF, 0x40, 0x10]  // 64 KB
    var protection: UInt8 = 0  // status register 1's BP bits
    var erased: [Int] = []  // sectors, in order
    var dead: [Int: Int] = [:]  // sector: how many more erases of it do nothing
    var unreadable: Set<Int> = []  // sectors whose reads fail
    var inISP = false, resets = 0

    var registers: [UInt32: UInt8] = [:]
    var written: [UInt32] = []  // every register a frame wrote, meant or not
    var refused: Set<UInt8> = []  // one-byte SERDB commands that are not taken
    var failingRegisters: Set<UInt32> = []
    var synced = false

    private var spi: [UInt8] = []  // since chip select went low
    private var enabled = false  // WEL
    private var longAddresses = false
    private var register: UInt32 = 0

    init(flash: [UInt8] = []) { self.flash = flash }

    func pause(_ microseconds: UInt32) {}

    func write(_ chip: UInt32, _ bytes: [UInt8]) -> Bool {
        chip == 0x49 ? isp(bytes) : chip == 0x59 ? serdb(bytes) : false
    }

    func read(_ chip: UInt32, sending first: UInt8, _ count: Int) -> [UInt8]? {
        guard first == 0x11 else { return nil }
        if chip == 0x59 {
            guard synced, !failingRegisters.contains(register) else { return nil }
            return (0..<UInt32(count)).map { registers[register + $0] ?? 0 }
        }
        guard chip == 0x49, inISP, let command = spi.first else { return nil }
        switch command {
        case 0x9F: return Array(id.prefix(count))
        case 0x05: return [protection | (enabled ? 2 : 0)]
        case 0x35: return [0]
        case 0x03: return unreadable.contains(spiAddress / SECTOR * SECTOR) ? nil : Array(flash[spiAddress..<spiAddress + count])
        default: return nil
        }
    }

    private var spiAddress: Int { Int(spi[1]) << 16 | Int(spi[2]) << 8 | Int(spi[3]) }

    private func isp(_ bytes: [UInt8]) -> Bool {
        if !inISP { inISP = bytes == Array("MSTAR".utf8); return inISP }
        switch bytes[0] {
        case 0x10: spi += bytes.dropFirst()
        case 0x12: carryOut(); spi = []
        case 0x24: inISP = false; resets += 1
        default: return false
        }
        return true
    }

    /// Chip select goes high: the flash acts on what it was sent.
    private func carryOut() {
        switch spi.first {
        case 0x06: enabled = true
        case 0x20 where enabled:
            enabled = false
            erased.append(spiAddress)
            if let left = dead[spiAddress], left > 0 { dead[spiAddress] = left - 1; return }
            flash.replaceSubrange(spiAddress..<spiAddress + SECTOR, with: repeatElement(0xFF, count: SECTOR))
        case 0x02 where enabled:
            enabled = false
            for (i, byte) in spi.dropFirst(4).enumerated() { flash[spiAddress + i] &= byte }
        default: break
        }
    }

    private func serdb(_ bytes: [UInt8]) -> Bool {
        if bytes == Array("SERDB".utf8) {
            defer { synced = true }
            return !synced
        }
        guard synced else { return false }
        if bytes.count == 1 {
            if refused.contains(bytes[0]) { return false }
            if bytes[0] == 0x53 { longAddresses = true }
            if bytes[0] == 0x45 { synced = false; longAddresses = false; return false }
            return true
        }
        let width = longAddresses ? 4 : 2
        register = bytes[1...width].reduce(0) { $0 << 8 | UInt32($1) }
        for (i, value) in bytes.dropFirst(1 + width).enumerated() {
            registers[register + UInt32(i)] = value
            written.append(register + UInt32(i))
        }
        return true
    }
}
