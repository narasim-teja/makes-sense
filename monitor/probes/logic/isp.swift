// The MStar scaler's ISP bridge, and the SPI flash behind it.
//
// The bridge answers on I2C 0x49 on the display's DDC bus. The framing follows
// flashrom's `mstarddc_spi` (Alexandre Boeglin, GPL-2.0), reimplemented here:
// enter ISP by writing the five bytes "MSTAR"; send SPI bytes as 0x10 then the
// bytes, several such writes inside one transaction if needed (chip select stays
// low); read by writing 0x11 then reading with a repeated start; end each
// transaction with 0x12 (chip select high); leave ISP with 0x24, which resets the
// scaler.
//
// Reading sends the flash only 0x9F, 0x05, 0x35 and 0x03. Writing erases, programs
// and verifies 4 KB sectors by the method the MST9U project
// (franc1sc0sv/monitor-firmware) measured, its ADR-0014: write enable, check WEL,
// 0x20 sector erase, check blank, 0x02 page program in 32-byte I2C writes, read
// back and compare, three tries.
import Foundation

let SECTOR = 4096, PAGE = 256
let REACH = 1 << 24  // what a 3-byte flash address can name; past it an address wraps to the boot code

/// The flash may hold neither file. The scaler is left in ISP: a reset would start what the flash holds.
struct HalfWritten: Error { let what: String }

struct Chip {
    let id: [UInt8]
    let maker: String
    let size: Int?  // bytes; nil when the id does not say

    /// From the three bytes of a JEDEC id, for the parts likely in a monitor.
    init(id: [UInt8]) {
        let makers: [UInt8: String] = [0xEF: "Winbond", 0xC2: "Macronix", 0x20: "Micron/ST", 0x1C: "EON", 0xBF: "SST", 0x9D: "ISSI", 0xC8: "GigaDevice"]
        self.id = id
        maker = makers[id[0]] ?? String(format: "0x%02X", id[0])
        size = (0x10...0x1A).contains(id[2]) ? 1 << Int(id[2]) : nil
    }

    var description: String { "Flash JEDEC id \(hexBytes(id)): \(maker), " + (size.map { "\($0 / 1024) KB" } ?? "size unknown") }

    /// How many bytes to dump, given the KB the user stated, if they did.
    func dumpSize(statedKB: Int?) throws -> Int {
        guard let bytes = statedKB.map({ $0 * 1024 }) ?? size else {
            throw Failure("The flash's id does not say its size. Find it from the marking on the chip and state it: dump <out.bin> <size-KB>")
        }
        if let size, bytes > size { throw Failure("The chip is \(size / 1024) KB; it has no \(bytes / 1024) KB to read.") }
        guard bytes <= REACH else { throw Failure("The chip is \(bytes / 1024) KB; this tool's 3-byte addresses reach \(REACH / 1024) KB.") }
        return bytes
    }
}

struct ISP {
    let bus: Bus
    var say: (String) -> Void = { print($0) }

    private let bridge: UInt32 = 0x49
    private let SEND: UInt8 = 0x10, READ: UInt8 = 0x11, END: UInt8 = 0x12, RESET: UInt8 = 0x24
    private let pace: UInt32 = 10_000  // I2C ops need pacing, as DDC/CI does
    private let piece = 32  // SPI bytes per I2C write inside a page program (the MST9U project's size)

    init(bus: Bus) { self.bus = bus }

    /// Enter ISP, do `body`, and reset the scaler however it ends, except half-written.
    func session(_ body: () throws -> Void) throws {
        enter()
        do {
            try body()
        } catch let e as HalfWritten {
            throw e
        } catch {
            reset()
            throw error
        }
        reset()
    }

    /// flashrom's lesson: send the handshake; if it is refused, assume the scaler is already in ISP
    /// and send END, then let the first SPI read be the real test. Retried, with a settle delay,
    /// since it may still be booting.
    private func enter() {
        for _ in 0..<8 {
            if send(Array("MSTAR".utf8)) { bus.pause(100_000); return }
            bus.pause(150_000)
        }
        _ = send([END])  // maybe already in ISP
        bus.pause(100_000)
    }

    private func reset() { _ = send([RESET]) }

    private func send(_ bytes: [UInt8]) -> Bool {
        defer { bus.pause(pace) }
        return bus.write(bridge, bytes)
    }

    /// One SPI transaction: send `command`, then read `count` bytes. Retried whole, since a single
    /// I2C op can drop; use it only for commands that are safe to repeat (reads, write enable).
    private func spi(_ command: [UInt8], read count: Int = 0, tries: Int = 4) -> [UInt8]? {
        for _ in 0..<tries {
            guard send([SEND] + command) else { _ = send([END]); continue }
            var out: [UInt8]? = []
            if count > 0 {
                out = bus.read(bridge, sending: READ, count)
                bus.pause(pace)
            }
            _ = send([END])
            if let out { return out }
        }
        return nil
    }

    private func addressed(_ command: UInt8, _ a: Int) -> [UInt8] {
        precondition((0..<REACH).contains(a))
        return [command, UInt8(a >> 16), UInt8(a >> 8 & 0xFF), UInt8(a & 0xFF)]
    }

    // ---- reading ----

    func chip() throws -> Chip {
        guard let id = spi([0x9F], read: 3) else { throw Failure("No reply to the JEDEC id read.") }
        return Chip(id: id)
    }

    /// Status registers 1 and 2.
    func status() throws -> (UInt8, UInt8) { (try register(0x05), try register(0x35)) }

    private func register(_ command: UInt8) throws -> UInt8 {
        guard let r = spi([command], read: 1) else { throw Failure(String(format: "status read 0x%02X failed", command)) }
        return r[0]
    }

    /// One read of `count` bytes at `a`, in one transaction.
    func readOnce(_ a: Int, _ count: Int) -> [UInt8]? { spi(addressed(0x03, a), read: count) }

    private func readSector(_ a: Int) -> [UInt8]? {
        var out: [UInt8] = []
        for p in stride(from: a, to: a + SECTOR, by: PAGE) {
            guard let page = readOnce(p, PAGE) else { return nil }
            out += page
        }
        return out
    }

    /// A sector, with up to three tries and a pause between: reading changes nothing, so a dropped
    /// read is simply asked again.
    private func readRetrying(_ a: Int) -> [UInt8]? {
        for attempt in 1...3 {
            if let d = readSector(a) { return d }
            say("  \(address(a)): read failed (try \(attempt))")
            bus.pause(500_000)
        }
        return nil
    }

    /// The first `total` bytes, added to `data` as they come, so a failure leaves what was read.
    func dump(_ total: Int, into data: inout [UInt8], progress: (Int) -> Void) throws {
        guard let step = [256, 128, 64, 32, 16].first(where: { readOnce(0, $0) != nil }) else {
            throw Failure("No read size worked; the scaler may need a power cycle.")
        }
        say("Dumping \(total / 1024) KB in \(step)-byte reads ...")
        while data.count < total {
            guard let part = readOnce(data.count, min(step, total - data.count)) else {
                throw Failure("\nRead failed at \(address(data.count)) (got \(data.count / 1024) KB).")
            }
            data += part
            progress(data.count)
        }
    }

    // ---- writing ----

    /// Write enable, then check the WEL bit: the proof the chip took it.
    private func writeEnable() throws {
        guard spi([0x06]) != nil else { throw Failure("write enable") }
        guard try register(0x05) & 0x02 != 0 else { throw Failure("WEL not set after write enable") }
    }

    private func waitIdle(ms: Int) throws {
        let start = Date()
        while try register(0x05) & 0x01 != 0 {
            if Date().timeIntervalSince(start) * 1000 > Double(ms) { throw Failure("flash busy after \(ms) ms") }
            bus.pause(2_000)
        }
    }

    private func eraseSector(_ a: Int) throws {
        try writeEnable()
        guard spi(addressed(0x20, a), tries: 1) != nil else { throw Failure("erase \(address(a))") }
        try waitIdle(ms: 2_000)
    }

    /// Page program of one 256-byte page: the command and address in one I2C
    /// write, the data in `piece`-byte writes, all inside one transaction. Not
    /// retried here: a dropped write leaves the page wrong, and the sector's
    /// verify catches it and starts the sector again from the erase.
    private func programPage(_ a: Int, _ data: ArraySlice<UInt8>) throws {
        precondition(a % PAGE == 0 && data.count == PAGE)
        try writeEnable()
        var ok = send([SEND] + addressed(0x02, a))
        var i = data.startIndex
        while ok && i < data.endIndex {
            let end = min(i + piece, data.endIndex)
            ok = send([SEND] + data[i..<end])
            i = end
        }
        _ = send([END])
        guard ok else { throw Failure("page program \(address(a))") }
        try waitIdle(ms: 50)
    }

    /// Erase, program and verify one sector so it holds `want`; three tries.
    private func writeSector(_ a: Int, _ want: ArraySlice<UInt8>) throws {
        precondition(a % SECTOR == 0 && want.count == SECTOR)
        let wanted = Array(want)
        for attempt in 1...3 {
            do {
                try eraseSector(a)
                guard let blank = readSector(a), blank.allSatisfy({ $0 == 0xFF }) else {
                    say("  \(address(a)): not blank after erase (try \(attempt))"); continue
                }
                for p in stride(from: 0, to: SECTOR, by: PAGE) where wanted[p..<p + PAGE].contains(where: { $0 != 0xFF }) {
                    try programPage(a + p, wanted[p..<p + PAGE])
                }
                guard let back = readSector(a) else { say("  \(address(a)): read back failed (try \(attempt))"); continue }
                if let bad = (0..<SECTOR).first(where: { back[$0] != wanted[$0] }) {
                    say(String(format: "  %@: verify differs at +0x%03X: got %02X, want %02X (try %d)", address(a), bad, back[bad], wanted[bad], attempt))
                    continue
                }
                return
            } catch {
                say("  \(address(a)): \(error) (try \(attempt))")
            }
        }
        throw Failure("sector \(address(a)) failed three times")
    }

    /// Refuse to write unless the chip's size is known and nothing is
    /// block-protected (SR1 BP bits, SR2 CMP): a protected chip would ignore the
    /// erase and the verify would fail on every try.
    private func writableSize() throws -> Int {
        let chip = try self.chip()
        say(chip.description)
        guard let size = chip.size else { throw Failure("the chip's size is not known from its id") }
        let (sr1, sr2) = try status()
        say(String(format: "Status registers: SR1 %02X, SR2 %02X", sr1, sr2))
        guard sr1 & 0x7C == 0, sr2 & 0x40 == 0 else { throw Failure("blocks are write-protected; not changing protection") }
        return size
    }

    /// Everything a write checks first. A refusal here has changed nothing, so `session` resets the scaler.
    private func beforeWriting<T>(_ checks: () throws -> T) throws -> T {
        do { return try checks() } catch { throw Failure("Nothing written: \(error).") }
    }

    /// Make the flash hold the plan's image. `any` lets it overwrite a sector that holds neither file.
    func write(_ plan: WritePlan, any: Bool) throws {
        // Every sector is read before any is erased: a bus that drops reads is found while nothing has
        // changed. Stopping between two sectors would hold the scaler in ISP half-written, where it
        // answers no EDID, so no later run could find it to finish.
        let todo = try beforeWriting {
            let size = try writableSize()
            guard size == plan.image.count else {
                throw Failure("the chip is \(size / 1024) KB, the files \(plan.image.count / 1024) KB")
            }
            return try plan.sectors.filter { a in
                guard let now = readRetrying(a) else { throw Failure("\(address(a)) could not be read") }
                if now[...] == plan.image[a..<a + SECTOR] { say("  \(address(a)): already the image, skipped"); return false }
                guard any || now[...] == plan.reference[a..<a + SECTOR] else {
                    throw Failure("\(address(a)) on the chip matches neither file (pass --any to overwrite it)")
                }
                return true
            }
        }
        let start = Date()
        do {
            for a in todo {
                try writeSector(a, plan.image[a..<a + SECTOR])
                say("  \(address(a)): written and verified")
            }
        } catch {
            say("FAILED: \(error). Putting back the reference ...")
            try putBack(plan)
            throw Failure("The image was not written: the flash holds the reference again.")
        }
        say(String(format: "Done in %.1f s. Resetting the scaler.", Date().timeIntervalSince(start)))
    }

    /// After a sector failed its three tries: the reference again, in this run, while the scaler can
    /// still be reached, in every sector where the files differ and the chip does not hold it
    /// already. That includes one an earlier run wrote and this one skipped.
    private func putBack(_ plan: WritePlan) throws {
        do {
            for a in plan.sectors {
                let want = plan.reference[a..<a + SECTOR]
                if let now = readRetrying(a), now[...] == want { continue }
                try writeSector(a, want)
                say("  \(address(a)): reference written and verified")
            }
        } catch {
            throw HalfWritten(what: "\(error)")
        }
    }

    /// Prove the write path on one sector that is blank and stays blank: write a
    /// pattern, verify it, erase it, verify blank again.
    func scratch(_ a: Int) throws {
        try beforeWriting {
            let size = try writableSize()
            guard a + SECTOR <= min(size, REACH) else { throw Failure("\(address(a)) is past the end of what can be written") }
            guard let before = readRetrying(a) else { throw Failure("\(address(a)) could not be read") }
            guard before.allSatisfy({ $0 == 0xFF }) else { throw Failure("\(address(a)) is not blank; scratch only uses blank sectors") }
        }
        do {
            let start = Date()
            say("Writing a test pattern to \(address(a)) ...")
            try writeSector(a, (0..<SECTOR).map { UInt8(truncatingIfNeeded: ($0 * 7 + ($0 >> 8)) ^ 0x5A) }[...])
            say(String(format: "  written and verified in %.1f s", Date().timeIntervalSince(start)))
            say("Erasing it back ...")
            try writeSector(a, [UInt8](repeating: 0xFF, count: SECTOR)[...])
            say("  blank again. The write path works.")
        } catch {
            throw HalfWritten(what: "\(error)")
        }
    }
}
