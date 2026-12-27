// What the command lines share: the two ways a run stops, numbers, and text a shell can be given back.
import Foundation

/// The command line is wrong. Nothing was sent to a display.
struct UsageError: Error, CustomStringConvertible { let description: String; init(_ d: String) { description = d } }

/// The work could not be done.
struct Failure: Error, CustomStringConvertible { let description: String; init(_ d: String) { description = d } }

/// Run a tool: print why it stopped, and exit 2 for a wrong command line or 1 for a failure.
func runTool(usage: String, _ body: () throws -> Void) {
    setbuf(stdout, nil)  // show progress even when piped
    do {
        try body()
    } catch let e as UsageError {
        print("\(e)\n\(usage)")
        exit(2)
    } catch {
        print("\(error)")
        exit(1)
    }
}

/// A number in hex, with or without 0x. No sign: a negative floor would protect nothing.
func hexNumber(_ text: String) throws -> UInt32 {
    let digits = text.hasPrefix("0x") || text.hasPrefix("0X") ? text.dropFirst(2) : text[...]
    guard digits.allSatisfy({ $0.isASCII && $0.isHexDigit }), let n = UInt32(digits, radix: 16) else {
        throw UsageError("\"\(text)\" is not a number in hex.")
    }
    return n
}

func hexByte(_ text: String) throws -> UInt8 {
    guard let b = UInt8(exactly: try hexNumber(text)) else { throw UsageError("\"\(text)\" is more than one byte.") }
    return b
}

/// A count in decimal, from 1 to `most`.
func count(_ text: String, of what: String, most: Int = 1 << 16) throws -> Int {
    guard let n = Int(text), (1...most).contains(n) else {
        throw UsageError("\"\(text)\" is not a number of \(what) from 1 to \(most).")
    }
    return n
}

/// `text` as one word of a shell command, whatever is in it.
func shellQuoted(_ text: String) -> String { "'" + text.replacingOccurrences(of: "'", with: "'\\''") + "'" }

/// `path` from the root, so that it means the same file in another folder.
func absolute(_ path: String, in folder: String = FileManager.default.currentDirectoryPath) -> String {
    path.hasPrefix("/") ? path : folder + "/" + path
}

func address(_ a: Int) -> String { String(format: "0x%06X", a) }

func hexBytes<S: Sequence>(_ bytes: S) -> String where S.Element == UInt8 {
    bytes.map { String(format: "%02X", $0) }.joined(separator: " ")
}
