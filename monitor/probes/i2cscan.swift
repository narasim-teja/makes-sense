// Which I2C addresses does each external display answer on? The point is to learn
// what there is besides DDC/CI (0x37) and EDID (0x50) -- in particular whether a
// vendor ISP/debug port is exposed.
//
// It asks only for reads, but macOS sends one offset byte before every read, so each
// address below is sent a single 0x00 first. On an EDID that is "from the start"; a
// chip nobody has tried this on could take it as something else.
//
//   ./build.sh && bin/i2cscan
import Foundation

/// Candidate 7-bit I2C addresses and what they usually are.
let addresses: [(UInt8, String)] = [
    (0x37, "DDC/CI control"),
    (0x50, "EDID block 0"),
    (0x51, "EDID block 1 / segment"),
    (0x30, "EDID write segment"),
    (0x49, "MStar ISP (SPI-flash bridge)"),
    (0x59, "MStar SERDB debug"),
    (0x4A, "ISP alt"),
    (0x35, "vendor alt"),
    (0x60, "vendor alt"),
]

@main
enum I2CScan {
    static func main() {
        setbuf(stdout, nil)
        forEachDisplay { bus in
            for (chip, what) in addresses {
                let bytes = bus.read(UInt32(chip), sending: 0, 16)
                print(String(format: "  0x%02X %-30@ %@ %@", chip, what as NSString, (bytes == nil ? "----" : "ACK ") as NSString, hexBytes(bytes ?? []) as NSString))
                bus.pause(20_000)
            }
        }
    }
}
