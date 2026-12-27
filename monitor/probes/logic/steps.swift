// serdb's command line, and the register steps `run` takes from a file, one a line, as
// `python -m hp_m27f` prints them:
//   w reg byte         write a byte
//   m reg value mask   read, change the masked bits, write back
//   r reg n            read n bytes
//   z reg ms           wait up to ms for the byte to read 0, and fail the run if it does not
import Foundation

enum SerdbCommand: Equatable {
    case check
    case run(display: String, path: String)
    case read(register: UInt32, count: Int, channel: Int)
    case watch(registers: [UInt32], seconds: Double)

    static let usage = """
        usage: serdb check | read <reg> [n] [channel] | watch <reg,reg,..> [seconds]
               serdb run <display> <file>                                                WRITES REGISTERS
        <display> is the name in the monitor's EDID. The reading commands take it from MSTAR_DISPLAY.
        """

    init(_ arguments: [String]) throws {
        guard let mode = arguments.first else { throw UsageError("Say what to do.") }
        let rest = Array(arguments.dropFirst())
        switch (mode, rest.count) {
        case ("check", 0): self = .check
        case ("run", 2): self = .run(display: rest[0], path: rest[1])
        case ("read", 1...3):
            let channel = rest.count > 2 ? Int(rest[2]) : EVERY_REGISTER
            guard let channel, (0...7).contains(channel) else { throw UsageError("\"\(rest[2])\" is not a channel from 0 to 7.") }
            self = .read(register: try hexNumber(rest[0]), count: try rest.count > 1 ? count(rest[1], of: "bytes") : 1, channel: channel)
        case ("watch", 1...2):
            let seconds = rest.count > 1 ? Double(rest[1]) : 10
            guard let seconds, seconds > 0, seconds.isFinite else { throw UsageError("\"\(rest[1])\" is not a number of seconds.") }
            self = .watch(registers: try rest[0].split(separator: ",", omittingEmptySubsequences: false).map { try hexNumber(String($0)) }, seconds: seconds)
        default:
            throw UsageError("\"\(arguments.joined(separator: " "))\" is not a command of this tool.")
        }
    }
}

struct Step: Equatable {
    enum Action: Equatable {
        case write(UInt8)
        case modify(UInt8, mask: UInt8)
        case read(Int)
        case wait(ms: Int)
    }
    let line: String  // as it was written, for the output
    let register: UInt32
    let action: Action

    init(_ line: String) throws {
        let f = line.split(whereSeparator: \.isWhitespace).map(String.init)
        do {
            switch (f.first, f.count) {
            case ("w", 3): action = .write(try hexByte(f[2]))
            case ("m", 4): action = .modify(try hexByte(f[2]), mask: try hexByte(f[3]))
            case ("r", 3): action = .read(try count(f[2], of: "bytes"))
            case ("z", 3): action = .wait(ms: try count(f[2], of: "ms", most: 600_000))
            default: throw UsageError("It is none of: w reg byte, m reg value mask, r reg n, z reg ms.")
            }
            register = try hexNumber(f[1])
        } catch {
            throw Failure("bad line: \(line)\n\(error)")
        }
        self.line = line
    }
}

/// Every step of a file, or none: a bad line is found before the first step is carried out.
func parseSteps(_ text: String) throws -> [Step] {
    let lines = text.split(whereSeparator: \.isNewline).map(String.init).filter { !$0.allSatisfy(\.isWhitespace) }
    guard !lines.isEmpty else { throw Failure("The file holds no steps.") }
    return try lines.map { try Step($0) }
}
