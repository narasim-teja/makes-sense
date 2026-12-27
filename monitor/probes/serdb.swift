// Read registers, and write them from a list, through a monitor's SERDB debug port,
// over the display cable, with the MCU left running. logic/registers.swift holds the protocol.
//
//   ./build.sh
//   bin/serdb check                   # read registers whose values the HP M27f's firmware sets
//   bin/serdb read <reg> [n] [ch]     # n bytes from a register number (channel 3 unless given)
//   bin/serdb watch <reg,reg,..> [s]  # print each change of these registers for s seconds
//   bin/serdb run <display> <file>    # WRITES: carry out register steps (logic/steps.swift says their form)
//
// Cutting the power at the cord undoes what `run` wrote, registers and RAM (the power
// button may not: RAM can keep its contents); flash is never touched.
//
// `run` names its display, by the name in its EDID. The others use MSTAR_DISPLAY.
import Foundation

@main
enum Serdb {
    static func main() {
        runTool(usage: SerdbCommand.usage) { try carryOut(SerdbCommand(Array(CommandLine.arguments.dropFirst()))) }
    }

    static func carryOut(_ command: SerdbCommand) throws {
        switch command {
        case .check:
            let port = Registers(bus: try display(named: displayToRead()))
            print(try read(port, 0x2D38, 8) + "   (flash base, PM: expect 00 60 00 00 00 60 00 00)")
            print(try read(port, 0x172010, 6) + "   (non-PM, written with 0x5555: expect 55 55 55 55 55 55)")
            print(try read(port, 0x101C04, 4) + "   (OSD canvas: expect 80 07 38 04, 1920 x 1080)")

        case .run(let name, let path):
            guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { throw Failure("cannot read \(path)") }
            let steps = try parseSteps(text)
            try Registers(bus: display(named: name)).run(steps)

        case .read(let register, let count, let channel):
            let port = Registers(bus: try display(named: displayToRead()))
            print("ch\(channel) " + (try read(port, register, count, channel: channel)))

        case .watch(let registers, let seconds):
            let port = Registers(bus: try display(named: displayToRead()))
            try port.session { watch(port, registers, seconds) }
        }
    }

    static func read(_ port: Registers, _ register: UInt32, _ count: Int, channel: Int = EVERY_REGISTER) throws -> String {
        let bytes = try port.session(channel: channel) { port.read(register, count) }
        guard bytes != nil else { throw Failure(Registers.line(register, nil)) }
        return Registers.line(register, bytes)
    }

    /// Poll each register (2 bytes), printing a line whenever one changes: for finding which register a
    /// button moves. A read that fails is asked again on the next round.
    static func watch(_ port: Registers, _ registers: [UInt32], _ seconds: Double) {
        var last = [UInt32: [UInt8]]()
        let end = Date().addingTimeInterval(seconds)
        print("watching \(registers.count) register(s) for \(seconds) s; press buttons now")
        while Date() < end {
            for reg in registers {
                guard let v = port.read(reg, 2) else { continue }
                if let prev = last[reg], prev != v {
                    let t = seconds - end.timeIntervalSinceNow
                    print(Registers.line(reg, prev) + " -> " + hexBytes(v).lowercased() + String(format: "  @%.1fs", t))
                }
                last[reg] = v
            }
        }
        print("done; final:")
        for reg in registers { print("  " + Registers.line(reg, last[reg])) }
    }
}
