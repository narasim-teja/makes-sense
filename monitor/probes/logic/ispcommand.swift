// mstar-isp's command line, and what a write is going to touch: all of it decided before the picture stops.
import Foundation

enum ISPCommand: Equatable {
    case jedec, status
    case dump(path: String, kb: Int?)
    case read1(count: Int)
    case scratch(display: String, address: Int)
    case write(display: String, image: String, reference: String, floor: Int, any: Bool)

    static let usage = """
        usage: mstar-isp jedec | status | dump <out.bin> [size-KB] | read1 [bytes]
               mstar-isp scratch <display> <sector-hex>                                  WRITES THE FLASH
               mstar-isp write <display> <image> <reference> <floor-hex> [--any]         WRITES THE FLASH
        <display> is the name in the monitor's EDID. The reading commands take it from MSTAR_DISPLAY.
        """

    init(_ arguments: [String]) throws {
        guard let mode = arguments.first else { throw UsageError("Say what to do.") }
        let rest = Array(arguments.dropFirst())
        switch (mode, rest.count) {
        case ("jedec", 0): self = .jedec
        case ("status", 0): self = .status
        case ("dump", 1...2):
            self = .dump(path: rest[0], kb: try rest.count > 1 ? count(rest[1], of: "KB", most: REACH / 1024) : nil)
        case ("read1", 0...1):
            self = .read1(count: try rest.isEmpty ? PAGE : count(rest[0], of: "bytes"))
        case ("scratch", 2):
            let a = Int(try hexNumber(rest[1]))
            guard a % SECTOR == 0 else { throw UsageError("\(address(a)) is not the start of a 4 KB sector.") }
            self = .scratch(display: rest[0], address: a)
        case ("write", 4),
             ("write", 5) where rest.last == "--any":
            self = .write(display: rest[0], image: rest[1], reference: rest[2], floor: Int(try hexNumber(rest[3])), any: rest.count == 5)
        default:
            throw UsageError("\"\(arguments.joined(separator: " "))\" is not a command of this tool.")
        }
    }
}

/// The 4 KB sectors that change when the flash goes from `reference` to `image`, two whole-flash files.
struct WritePlan {
    let image: [UInt8], reference: [UInt8]
    let sectors: [Int]

    /// Refuses files that are not one flash's, and any change below `floor` (the boot code).
    init(image: [UInt8], reference: [UInt8], floor: Int) throws {
        guard image.count == reference.count, !image.isEmpty, image.count % SECTOR == 0 else {
            throw Failure("The two files differ in size or are not whole sectors.")
        }
        guard image.count <= REACH else { throw Failure("The files are over \(REACH / 1024) KB, which 3-byte flash addresses cannot reach.") }
        sectors = stride(from: 0, to: image.count, by: SECTOR).filter { image[$0..<$0 + SECTOR] != reference[$0..<$0 + SECTOR] }
        if let low = sectors.first(where: { $0 < floor }) { throw Failure("Refusing: \(address(low)) is below the floor \(address(floor)).") }
        self.image = image
        self.reference = reference
    }
}

/// The command that puts `reference` back over a half-written `image`. It is pasted into a new shell,
/// in any folder, so it names the display and every file in full.
func undoCommand(tool: String, display: String, image: String, reference: String, floor: Int) -> String {
    ([tool, "write", display, absolute(reference), absolute(image)].map(shellQuoted) + [String(floor, radix: 16), "--any"]).joined(separator: " ")
}
