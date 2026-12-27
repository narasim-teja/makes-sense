// MStar scaler ISP over the Mac's display I2C: read, and write when asked to by
// hand, the monitor's SPI flash. A bad write can brick the monitor: read
// README.md first. logic/isp.swift holds the protocol and the checks.
//
// Entering ISP stops the scaler running the panel, so the picture freezes
// until the reset at the end (or a power cycle). The bridge is part of the
// scaler's hardware, not its firmware: the MST9U project
// (franc1sc0sv/monitor-firmware) restored stock over it after flashing a
// modified image.
//
//   ./build.sh
//   bin/mstar-isp jedec                  # flash id, then reset
//   bin/mstar-isp status                 # id and status registers: is any block protected?
//   bin/mstar-isp dump out.bin [KB]      # read the flash to a file
//   bin/mstar-isp read1 [n]              # one read of n bytes at 0: does a read of this size work?
//   bin/mstar-isp scratch <display> <hex-addr>
//                                        # WRITES: pattern into one blank sector, verify, erase it back
//   bin/mstar-isp write <display> <image> <reference> <floor-hex> [--any]
//                                        # WRITES: every 4 KB sector where image and reference differ
//
// `write` takes two whole-flash files. It writes only sectors where they
// differ, refuses any below the floor (the boot code), and before erasing a
// sector checks that the flash still holds the reference there (or already
// holds the image, and skips it). `--any` lets it overwrite a sector that
// matches neither, for recovering from a half-written one. On success it
// resets the scaler. If a sector fails three times, it puts the reference
// back in every sector that does not hold it, resets the scaler and exits 1.
// Only if that fails too does it leave the scaler in ISP; it then prints the
// command that puts the reference back after a power cycle.
//
// A command that writes names its display, by the name in its EDID. The others
// use MSTAR_DISPLAY.
import Foundation

@main
enum MstarISP {
    static func main() {
        runTool(usage: ISPCommand.usage) { try carryOut(ISPCommand(Array(CommandLine.arguments.dropFirst()))) }
    }

    static func carryOut(_ command: ISPCommand) throws {
        switch command {
        case .jedec, .status:
            let isp = try connect(displayToRead())
            try isp.session {
                print(try isp.chip().description)
                guard command == .status else { return }
                let (sr1, sr2) = try isp.status()
                print(String(format: "  SR1 %02X (BP bits %@), SR2 %02X (CMP %d)", sr1, sr1 & 0x7C == 0 ? "clear" : "SET", sr2, (sr2 >> 6) & 1))
            }

        case .dump(let path, let kb):
            try dump(to: path, kb: kb)

        case .read1(let count):
            let isp = try connect(displayToRead())
            try isp.session {
                print("\(try isp.chip().description); now reading \(count) bytes at 0")
                guard let data = isp.readOnce(0, count) else { throw Failure("0x03 read of \(count) bytes FAILED") }
                print("got \(data.count) bytes: \(hexBytes(data.prefix(32)))")
            }

        case .scratch(let display, let a):
            let isp = try connect(display)
            let look = "MSTAR_DISPLAY=\(shellQuoted(display)) \(shellQuoted(tool)) status"
            try leftInISP("\(look)\nto see that it answers. Sector \(address(a)) was blank and may still hold the test pattern.") {
                try isp.session { try isp.scratch(a) }
            }

        case .write(let display, let image, let reference, let floor, let any):
            let plan = try WritePlan(image: load(image), reference: load(reference), floor: floor)
            print("Sectors that differ: " + (plan.sectors.isEmpty ? "none, so there is nothing to write" : plan.sectors.map(address).joined(separator: " ")))
            if plan.sectors.isEmpty { return }
            let isp = try connect(display)
            try leftInISP(undoCommand(tool: tool, display: display, image: image, reference: reference, floor: floor)) {
                try isp.session { try isp.write(plan, any: any) }
            }
        }
    }

    static let tool = absolute(Bundle.main.executablePath ?? CommandLine.arguments[0])

    static func connect(_ name: String) throws -> ISP {
        let bus = try display(named: name, waitSeconds: 20)
        print("Display: \(name)")
        return ISP(bus: bus)
    }

    static func load(_ path: String) throws -> [UInt8] {
        guard let d = FileManager.default.contents(atPath: path) else { throw Failure("Cannot read \(path)") }
        return [UInt8](d)
    }

    /// Do a write; if it ends half-written, say what to do. In ISP the scaler answers no EDID, so no
    /// later run finds it until the monitor is power-cycled.
    static func leftInISP(_ next: String, _ body: () throws -> Void) throws {
        do { try body() } catch let e as HalfWritten {
            throw Failure("""
                FAILED: \(e.what).
                The scaler is left in ISP mode: the picture is frozen, and this tool cannot find it there again.
                Turn the monitor off and on at its power cord, then run:
                \(next)
                """)
        }
    }

    /// A dump may be the only way back, so it never replaces a file; and a path that cannot be written is
    /// found before the picture stops, not after the seven minutes a dump takes.
    static func dump(to path: String, kb: Int?) throws {
        guard !FileManager.default.fileExists(atPath: path) else { throw Failure("\(path) exists; a dump never replaces a file.") }
        let folder = URL(fileURLWithPath: path).deletingLastPathComponent().path
        guard FileManager.default.isWritableFile(atPath: folder) else { throw Failure("Cannot write in \(folder).") }
        let isp = try connect(displayToRead())
        var data: [UInt8] = []
        do {
            try isp.session {
                let chip = try isp.chip()
                print(chip.description)
                try isp.dump(chip.dumpSize(statedKB: kb), into: &data) { done in
                    if done % (64 * 1024) == 0 { FileHandle.standardError.write(Data("[\(done / 1024)K]".utf8)) }
                }
            }
        } catch {
            if !data.isEmpty {
                do {
                    try save(data, to: path + ".partial", options: [])
                    print("\nWhat was read is in \(path).partial.")
                } catch let unsaved { print("\n\(unsaved)") }
            }
            throw error
        }
        try save(data, to: path, options: .withoutOverwriting)
        FileHandle.standardError.write(Data("\n".utf8))
        print("Wrote \(data.count) bytes to \(path).")
    }

    static func save(_ data: [UInt8], to path: String, options: Data.WritingOptions) throws {
        do { try Data(data).write(to: URL(fileURLWithPath: path), options: options) } catch {
            throw Failure("Cannot write \(path): \(error.localizedDescription)")
        }
    }
}
