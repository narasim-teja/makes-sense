// What the tools ask of a display's I2C bus. shared/display.swift is the real one;
// the tests put a pretended monitor behind the same three calls.

protocol Bus {
    /// One write transfer to `chip`: these bytes on the wire after its address.
    func write(_ chip: UInt32, _ bytes: [UInt8]) -> Bool
    /// Send the one byte `first` to `chip`, then read `count` bytes from it. macOS
    /// has no read that sends nothing first.
    func read(_ chip: UInt32, sending first: UInt8, _ count: Int) -> [UInt8]?
    func pause(_ microseconds: UInt32)
}
