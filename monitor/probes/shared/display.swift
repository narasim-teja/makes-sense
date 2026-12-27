// The external displays of an Apple Silicon Mac, and the I2C bus (the DDC lines) of each, through
// macOS's private IOAVService calls. The only file that reaches a monitor; the tests leave it out.
import Foundation
import IOKit

@_silgen_name("IOAVServiceCreateWithService")
private func IOAVServiceCreateWithService(_ allocator: CFAllocator?, _ service: io_service_t) -> Unmanaged<CFTypeRef>?
@_silgen_name("IOAVServiceWriteI2C")
private func IOAVServiceWriteI2C(_ service: CFTypeRef, _ chip: UInt32, _ first: UInt32, _ rest: UnsafeMutableRawPointer, _ size: UInt32) -> IOReturn
@_silgen_name("IOAVServiceReadI2C")
private func IOAVServiceReadI2C(_ service: CFTypeRef, _ chip: UInt32, _ first: UInt32, _ buf: UnsafeMutableRawPointer, _ size: UInt32) -> IOReturn

struct DisplayBus: Bus {
    fileprivate let service: CFTypeRef

    /// The call takes the first byte on the wire as an argument and the rest as a buffer.
    func write(_ chip: UInt32, _ bytes: [UInt8]) -> Bool {
        precondition(!bytes.isEmpty)
        var rest = bytes.count > 1 ? Array(bytes[1...]) : [0]  // never an empty buffer
        return IOAVServiceWriteI2C(service, chip, UInt32(bytes[0]), &rest, UInt32(bytes.count - 1)) == kIOReturnSuccess
    }

    func read(_ chip: UInt32, sending first: UInt8, _ count: Int) -> [UInt8]? {
        var buf = [UInt8](repeating: 0xA5, count: count)  // 0xA5 shows a read that returned nothing
        return IOAVServiceReadI2C(service, chip, UInt32(first), &buf, UInt32(count)) == kIOReturnSuccess ? buf : nil
    }

    func pause(_ microseconds: UInt32) { usleep(microseconds) }
}

/// Every external display, with the name in its EDID if it gives one.
func externalDisplays() -> [(name: String?, bus: DisplayBus)] {
    var found: [(name: String?, bus: DisplayBus)] = []
    var iter: io_iterator_t = 0
    IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("DCPAVServiceProxy"), &iter)
    while case let svc = IOIteratorNext(iter), svc != 0 {
        let loc = IORegistryEntryCreateCFProperty(svc, "Location" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? String
        guard loc == "External", let service = IOAVServiceCreateWithService(kCFAllocatorDefault, svc)?.takeRetainedValue() else { continue }
        let bus = DisplayBus(service: service)
        found.append((displayName(bus), bus))
    }
    return found
}

/// The one external display named `wanted`. Waits for it, since its scaler may still be rebooting.
func display(named wanted: String, waitSeconds: Int = 0) throws -> DisplayBus {
    var found = externalDisplays()
    for _ in 0..<waitSeconds where !found.contains(where: { $0.name == wanted }) {
        sleep(1)
        found = externalDisplays()
    }
    return found[try onlyDisplay(named: wanted, among: found.map(\.name))].bus
}

/// Do `body` with each external display in turn, under a heading.
func forEachDisplay(_ body: (DisplayBus) -> Void) {
    let found = externalDisplays()
    if found.isEmpty { print("no external display services found") }
    for (n, display) in found.enumerated() {
        print("== external display \(n + 1): \(display.name.map { "\"\($0)\"" } ?? "gives no name") ==")
        body(display.bus)
    }
}
