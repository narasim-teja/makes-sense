// The tools' logic, against a pretended monitor. ../test.sh builds and runs this. It is
// compiled without shared/display.swift, so it cannot reach a display.
import Foundation

var failures = 0

func check(_ ok: Bool, _ what: String) {
    print((ok ? "ok    " : "FAIL  ") + what)
    if !ok { failures += 1 }
}

/// What `body` throws, as text; "" if it does not.
func refusal(_ body: () throws -> Void) -> String {
    do { try body(); return "" } catch let e as HalfWritten { return "half written: \(e.what)" } catch { return "\(error)" }
}

// ---- which display ----

func edid(_ name: String) -> [UInt8] {
    var e = [UInt8](repeating: 0, count: EDID_BYTES)
    e.replaceSubrange(72..<90, with: [0, 0, 0, 0xFC, 0] + Array((name + "\n").utf8) + [UInt8](repeating: 0x20, count: 12 - name.count))
    return e
}
check(edidName(edid("HP M27f FHD")) == "HP M27f FHD", "the name is read from an EDID")
check(edidName([UInt8](repeating: 0, count: 128)) == nil && edidName([]) == nil, "an EDID without a name gives none")
check((try? onlyDisplay(named: "B", among: ["A", nil, "B"])) == 2, "the one display with the name is used")
let twins = refusal { _ = try onlyDisplay(named: "B", among: ["B", "A", "B"]) }
check(twins.contains("2 external displays") && twins.contains("\"A\""), "two with the name are refused, and all are listed")
let none = refusal { _ = try onlyDisplay(named: "C", among: ["A", nil]) }
check(none.contains("\"A\"") && none.contains("gives no name"), "none with the name is refused, and all are listed")
check(refusal { _ = try onlyDisplay(named: "C", among: []) }.contains("None was found"), "no display at all is said")
check(displayToRead([:]) == "HP M27f FHD" && displayToRead(["MSTAR_DISPLAY": "X"]) == "X", "MSTAR_DISPLAY names the display to read")

// ---- mstar-isp's command line ----

func isp(_ words: String...) -> ISPCommand? { try? ISPCommand(words) }
check(isp("write", "M", "i", "r", "0x6000", "--any") == .write(display: "M", image: "i", reference: "r", floor: 0x6000, any: true), "write takes a display, two files, a floor and --any")
check(isp("write", "M", "i", "r", "6000") == .write(display: "M", image: "i", reference: "r", floor: 0x6000, any: false), "the floor is hex")
check(isp("write", "i", "r", "6000") == nil && isp("write", "i", "r", "6000", "--any") == nil, "a write that names no display is refused")
check(isp("write", "M", "i", "r", "-6000") == nil && isp("write", "M", "i", "r", "") == nil && isp("write", "M", "i", "r", "60x00") == nil, "a floor that is not plain hex is refused")
check(isp("write", "M", "i", "r", "6000", "--ayn") == nil && isp("write", "M", "i", "r", "6000", "--any", "x") == nil, "an unknown word is refused")
check(isp("scratch", "M", "F000") == .scratch(display: "M", address: 0xF000), "scratch takes a display and a sector")
check(isp("scratch", "F000") == nil && isp("scratch", "M", "F001") == nil, "scratch refuses no display, and an address inside a sector")
check(isp("dump", "o") == .dump(path: "o", kb: nil) && isp("dump", "o", "512") == .dump(path: "o", kb: 512), "dump takes a file and a size")
check(isp("dump") == nil && isp("dump", "o", "0") == nil && isp("dump", "o", "x") == nil && isp("dump", "o", "99999999999999999") == nil, "dump refuses a bad size")
check(isp() == nil && isp("read1", "-1") == nil && isp("jedec", "x") == nil, "nothing, a bad count and a word too many are refused")

let awkward = ["/bin/it's", "a b", "$HOME", "`x`", "\"q\"", "\\", "*", "--any"]
let shell = Process(), pipe = Pipe()
shell.executableURL = URL(fileURLWithPath: "/bin/sh")
shell.arguments = ["-c", "printf '%s\\n' " + awkward.map(shellQuoted).joined(separator: " ")]
shell.standardOutput = pipe
try shell.run()
let echoed = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
check(echoed == awkward.map { $0 + "\n" }.joined(), "a quoted word comes out of the shell as it went in")
check(undoCommand(tool: "/t/mstar-isp", display: "HP M27f FHD", image: "/new.bin", reference: "/my dump.bin", floor: 0x6000)
    == "'/t/mstar-isp' 'write' 'HP M27f FHD' '/my dump.bin' '/new.bin' 6000 --any", "the undo command names the display and swaps the files")
check(absolute("a.bin", in: "/x y") == "/x y/a.bin" && absolute("/a.bin", in: "/x") == "/a.bin", "a path is made absolute")

// ---- the flash's size ----

let known = Chip(id: [0xEF, 0x40, 0x14]), unknown = Chip(id: [0xEF, 0x40, 0x99])
check((try? known.dumpSize(statedKB: nil)) == 1 << 20 && (try? known.dumpSize(statedKB: 64)) == 64 << 10, "a dump is the chip's size, or the size stated")
check(refusal { _ = try known.dumpSize(statedKB: 2048) } != "", "a dump larger than the chip is refused")
check(refusal { _ = try unknown.dumpSize(statedKB: nil) }.contains("state it") && (try? unknown.dumpSize(statedKB: 512)) == 512 << 10, "an unknown size is refused unless it is stated")
check(refusal { _ = try Chip(id: [0xEF, 0x40, 0x19]).dumpSize(statedKB: nil) } != "", "a chip past 3-byte addresses is refused")

// ---- what a write touches ----

let size = 1 << 16
let reference = (0..<size).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ $0 >> 9) }
var image = reference
for a in [0x7010, 0x9000, 0x9FFF, 0xF123] { image[a] ^= 0x55 }
let plan = try WritePlan(image: image, reference: reference, floor: 0x6000)
check(plan.sectors == [0x7000, 0x9000, 0xF000], "only the sectors that differ are planned")
check(refusal { _ = try WritePlan(image: image, reference: reference, floor: 0x7001) }.contains("below the floor"), "a change below the floor is refused")
check((try? WritePlan(image: image, reference: reference, floor: 0x7000)) != nil, "a change at the floor is not")
check(refusal { _ = try WritePlan(image: image, reference: Array(reference.dropLast()), floor: 0) } != "" && refusal { _ = try WritePlan(image: [1], reference: [2], floor: 0) } != "", "files that are not whole flashes are refused")
check(refusal { _ = try WritePlan(image: [UInt8](repeating: 0, count: REACH + SECTOR), reference: [UInt8](repeating: 0, count: REACH + SECTOR), floor: 0) } != "", "files past 3-byte addresses are refused: they would wrap below the floor")

// ---- writing ----

/// Write `plan` to a monitor made by `setup`; the monitor after it, and how it ended.
func write(any: Bool = false, _ setup: (PretendMonitor) -> Void) -> (PretendMonitor, String) {
    let m = PretendMonitor(flash: reference)
    setup(m)
    var isp = ISP(bus: m)
    isp.say = { _ in }
    return (m, refusal { try isp.session { try isp.write(plan, any: any) } })
}
func untouched(_ r: (PretendMonitor, String), _ why: String) -> Bool {
    r.0.erased.isEmpty && r.0.resets == 1 && r.1.hasPrefix("Nothing written") && r.1.contains(why)
}

var r = write { _ in }
check(r.1 == "" && r.0.flash == image && r.0.erased == plan.sectors && r.0.resets == 1, "a write leaves the image, erases only the planned sectors and resets")
r = write { $0.flash = image }
check(r.1 == "" && r.0.erased.isEmpty && r.0.resets == 1, "sectors that hold the image are skipped")
check(untouched(write { $0.flash[0x9000] = image[0x9000] ^ 1 }, "matches neither"), "a sector that holds neither file stops the write before it erases")
r = write(any: true) { $0.flash[0x9000] = image[0x9000] ^ 1 }
check(r.1 == "" && r.0.flash == image, "--any overwrites it")
check(untouched(write { $0.unreadable = [0xF000] }, "0x00F000 could not be read"), "a sector that cannot be read stops the write before it erases")
check(untouched(write { $0.protection = 0x04 }, "write-protected"), "a protected chip is not written")
check(untouched(write { $0.id[2] = 0x11 }, "128 KB"), "a chip of another size is not written")
check(untouched(write { $0.id[2] = 0 }, "not known"), "a chip of unknown size is not written")
r = write { $0.dead = [0x9000: 2] }
check(r.1 == "" && r.0.flash == image && r.0.erased.filter { $0 == 0x9000 }.count == 3, "a sector gets three tries, each checked blank and read back")
r = write { $0.dead = [0xF000: 3] }
check(r.1.contains("holds the reference again") && r.0.flash == reference && r.0.resets == 1, "after a third failure the reference is put back, and the scaler reset")
r = write { $0.flash.replaceSubrange(0x7000..<0x8000, with: image[0x7000..<0x8000]); $0.dead = [0xF000: 3] }
check(r.0.flash == reference, "that includes a sector an earlier run wrote")
r = write { $0.dead = [0x9000: 100]; $0.flash[0x9000] = image[0x9000] ^ 1 }
check(untouched(r, "matches neither"), "a dead sector that holds neither file is not begun")
r = write(any: true) { $0.dead = [0x9000: 100]; $0.flash[0x9000] = image[0x9000] ^ 1 }
check(r.1.hasPrefix("half written") && r.0.resets == 0 && r.0.inISP, "if that fails too, the scaler is left in ISP and it is said")

// ---- scratch, dump ----

func scratch(_ a: Int, _ setup: (PretendMonitor) -> Void) -> (PretendMonitor, String) {
    let m = PretendMonitor(flash: reference)
    m.flash.replaceSubrange(0xE000..<0xF000, with: repeatElement(0xFF, count: SECTOR))
    setup(m)
    var isp = ISP(bus: m)
    isp.say = { _ in }
    return (m, refusal { try isp.session { try isp.scratch(a) } })
}
r = scratch(0xE000) { _ in }
check(r.1 == "" && r.0.erased == [0xE000, 0xE000] && r.0.flash[0xE000..<0xF000].allSatisfy { $0 == 0xFF } && r.0.resets == 1, "scratch writes a blank sector and leaves it blank")
check(untouched(scratch(0xD000) { _ in }, "not blank"), "scratch refuses a sector in use, and resets the scaler")
check(untouched(scratch(0x10000) { _ in }, "past the end"), "scratch refuses a sector past the end, and resets the scaler")
check(untouched(scratch(0xE000) { $0.id[2] = 0 }, "not known"), "scratch refuses a chip of unknown size, and resets the scaler")
r = scratch(0xE000) { $0.dead = [0xE000: 1000] }
check(r.1.hasPrefix("half written") && r.0.resets == 0, "a scratch that fails while writing leaves the scaler in ISP")

let read = PretendMonitor(flash: reference)
var reader = ISP(bus: read), data: [UInt8] = []
reader.say = { _ in }
try reader.session { try reader.dump(size, into: &data) { _ in } }
check(data == reference && read.erased.isEmpty && read.resets == 1, "a dump is the flash")
read.unreadable = [0x3000]
data = []
check(refusal { try reader.session { try reader.dump(size, into: &data) { _ in } } }.contains("0x003000") && data.count == 0x3000 && read.resets == 2, "a dump that fails keeps what it read, and resets the scaler")

// ---- serdb ----

func serdb(_ words: String...) -> SerdbCommand? { try? SerdbCommand(words) }
check(serdb("run", "M", "f") == .run(display: "M", path: "f") && serdb("run", "f") == nil, "run takes a display and a file")
check(serdb("read", "0x2D38", "8") == .read(register: 0x2D38, count: 8, channel: 3) && serdb("read", "2D38", "8", "9") == nil && serdb("read", "2D38", "x") == nil, "read checks its count and channel")
check(serdb("watch", "2D38,10", "2") == .watch(registers: [0x2D38, 0x10], seconds: 2) && serdb("watch", "2D38,zz") == nil, "watch refuses a list with a bad register")

let script = "w 101d10 05\nm 101d11 0f 3c\nr 101d10 4\nz 101d14 2000\n"
let steps = try parseSteps(script)
check(steps.map(\.action) == [.write(5), .modify(0x0F, mask: 0x3C), .read(4), .wait(ms: 2000)] && steps[0].register == 0x101D10, "each kind of step is parsed")
for bad in ["w 101d10", "w 101d10 100", "w zz 05", "m 101d10 05", "r 101d10 0", "r 101d10 x", "z 101d10 -1", "q 101d10 05", "w 101d10 05 06"] {
    check(refusal { _ = try parseSteps(script + bad) }.contains("bad line: \(bad)"), "refused before any step: \(bad)")
}
check(refusal { _ = try parseSteps(" \n") } != "", "a file of no steps is refused")

/// Run `text` on a monitor made by `setup`: the monitor after it, what it printed, and how it ended.
func run(_ text: String, _ setup: (PretendMonitor) -> Void) -> (m: PretendMonitor, lines: [String], end: String) {
    let m = PretendMonitor()
    m.registers = [0x101D10: 0xAA, 0x101D11: 0xF1, 0x101D12: 0x0B, 0x101D13: 0xCC]
    setup(m)
    var lines: [String] = []
    var port = Registers(bus: m)
    port.say = { lines.append($0) }
    let end = refusal { try port.run(try parseSteps(text)) }
    return (m, lines, end)
}
var s = run(script) { _ in }
check(s.end == "" && s.m.written == [0x101D10, 0x101D11] && !s.m.synced, "run writes the registers it was told to, and leaves the port")
check(s.lines == ["w 101d10 05", "m 101d11 0f 3c   (f1 -> cd)", "0x101D10: 05 cd 0b cc", "z 101d14 2000"], "run prints the form hp_m27f reads")
s = run(script) { $0.synced = true }
check(s.end == "", "a port left open by a killed run is closed and opened again")
for byte: UInt8 in [0x81, 0x83, 0x84, 0x53, 0x7F, 0x35, 0x71] {
    s = run(script) { $0.refused = [byte] }
    check(s.end.contains(String(format: "0x%02X", byte)) && s.lines.isEmpty && s.m.written.isEmpty && !s.m.synced, String(format: "setup byte 0x%02X refused: no register is touched, and the port is left", byte))
}
s = run("r 101d10 4\nw 101d10 05\n") { $0.failingRegisters = [0x101D10] }
check(s.end == "failed: r 101d10 4" && s.lines == ["0x101D10: failed"] && s.m.written.isEmpty, "a read that fails stops the run, and it fails")
s = run("z 101d10 20\nw 101d10 05\n") { _ in }
check(s.end == "timed out: z 101d10 20" && s.m.written.isEmpty, "a wait that never ends stops the run, and it fails")

print(failures == 0 ? "all passed" : "\(failures) failed")
exit(failures == 0 ? 0 : 1)
