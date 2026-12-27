# aeon: a clean-room MStar AEON R2 disassembler and assembler

MStar's **AEON R2** is the CPU in the HP M27f's scaler and in others of MStar's
chips: a 32-bit RISC derived from OpenRISC, with a **variable-length 16/24/32-bit**
instruction encoding and **big-endian** instruction words. This package decodes
and assembles that machine code, analyses and emulates it, and compiles C for it,
so a monitor's firmware can be read and new code built and tested before it runs
on the chip.

**Clean-room.** The encodings are facts about the ISA, re-stated in our own
notation in `aeon/isa.py`. The sources are cited there: AEONR2CONS's
vendor-derived tables first, ghidra-aeon second. No tables or code are copied.

## Design: one table, two directions

| Module | Job |
|---|---|
| `aeon/encoding.py` | The machinery. A `Form` is a bit pattern plus an operand template, and its mask, field positions, sign, scale, printing and parsing are all derived from that. A `FormTable` refuses to build if two forms could match one word. |
| `aeon/isa.py` | The AEON R2 facts: the width rule and 142 forms (the vendor's base R2 set plus a few extensions). |
| `aeon/decoder.py`, `aeon/assembler.py` | Thin layers over the same table, so they cannot disagree about a field. |
| `aeon/targets.py` | **Correctness check**: every pc-relative target in real code must land on an instruction boundary. |
| `aeon/roundtrip.py` | **Consistency check**: decode, re-assemble, compare bytes. It proves the printed syntax loses nothing; it cannot prove the table right. |
| `aeon/abi.py` | The vendor gcc calling convention: arguments r3–r8, result r3, link r9, callee-saved r10–r22. |
| `aeon/semantics.py` | What instructions compute for the analyses: arithmetic, loads/stores, compares, the flag, `cmov`. |
| `aeon/values.py` | Constant propagation over the control-flow graph, with stack-frame slots, the compare flag, and only the branch edges that can run. |
| `aeon/memory.py` | Loads and stores with their addresses and stored values, where known. |
| `aeon/program.py` | A code region as a program: functions, callers and tail calls, call arguments, one function analysed with given arguments, and arguments resolved through callers. |
| `aeon/stack.py` | Worst-case stack depth over the call graph, with what it cannot bound reported. |
| `aeon/emulate.py` | Runs machine code on concrete values, by the tables in `semantics`; an instruction they do not describe stops the run. |
| `aeon/memmap.py` | The 32-bit constants the code builds from a `movhi` (via `values`). |
| `aeon/gcc.py` | C to OpenRISC assembly: GCC's `or1k-elf` backend in a container (`toolchain/Dockerfile`), cached by content. |
| `aeon/openrisc.py` | That assembly translated for the AEON and placed: delay slots resolved, missing compares mirrored, data little-endian, shortest forms. |
| `aeon/harness.py` | Runs translated C in the emulator on a memory that refuses mixed-width reads (the one byte-order error translation cannot catch). |

Firmware-specific findings (one dump's layout, its registers, its OSD) live
in `../../displays/<display>/`, and the scaler chip in `../../scalers/mt9700/`.

To add an instruction, add one `_form(...)` line to `aeon/isa.py`. The table
checks itself when imported, and `tests/test_isa.py` round-trips every form at
its operand extremes.

## C for the AEON

The AEON R2 is an OpenRISC 1000 with its own encodings and no delay slots, so C is compiled by
GCC's OpenRISC backend and its assembly is translated instruction by instruction
(`aeon/openrisc.py` says how each difference is handled). Verified:
- `tests/test_openrisc.py`: every compare against OpenRISC's meaning on edge and random values,
  delay slots on both paths, relocations, constants written little-endian.
- `tests/test_gcc.py` (needs a container runtime): division, compares, shifts, extension,
  sorting, structs, constant tables and recursion, compiled and run, equal to Python on random
  inputs; punning is caught.
- On the HP M27f: a hashed battery of the instructions GCC emits gave the same hash on the
  chip as in the emulator, for 5 of 5 seeds.

## The encoding, in one paragraph

The first byte's top three bits give the width; its top six bits are the
opcode (`byte0 >> 2`):

| First byte | top 3 bits | width | family |
|---|---|---|---|
| `0x00`–`0x7F` | `000`–`011` | 24-bit | `bn.*` |
| `0x80`–`0x9F` | `100` | 16-bit | `bt.*` |
| `0xA0`–`0xFF` | `101`–`111` | 32-bit | `bg.*` |

Instructions are byte-aligned. Branch, jump and call displacements are signed
**byte** offsets from the branch instruction's own address. That is measured,
not assumed: see below.

## What is verified, and how

- **Vendor vectors** (`tests/test_isa.py`): 24 instructions from the vendor
  objdump listing in AEONR2CONS decode to the same meaning and assemble to the
  same bytes. 5 words quoted in ghidra-aeon decode to the meaning it gives. The
  encodings easiest to get wrong are also checked on words built bit by bit from
  the documented layout, not through the table.
- **Real firmware** (`../../displays/hp_m27f/tests/test_decoding.py`, needs that
  display's dump). Measured on the HP M27f's code region (addresses
  0x4000-0x4E421):
  - all **20,117 / 20,117** in-region targets land on an instruction start;
  - reading displacements as halfwords gives 32.23%, and counting from the
    next instruction gives 25.32%, so the check can tell readings apart;
  - 0 of 96,195 words are `unknown`;
  - all 96,195 re-assemble to identical bytes (consistency).

This package holds no firmware and no facts about one: those live in
`../../displays/<display>/`.

Not verified: the extension forms (`bt.stack`, `pclwz`, `mlwz`/`msw`,
`getpcofs`/`addpcofs`) come from the vendor table only. None occur in the code
region above.

## Use

Offsets are into the file you give. Start listings on the instruction
stream; a listing started mid-instruction takes a few words to resync. For
the HP M27f dump the code starts at file offset 0x0A000 (address 0x4000);
add `--base=-0x6000` to print addresses instead of offsets.

```
uv run python -m aeon fw.bin --start 0x0A000 --count 48           # disassemble
uv run python -m aeon fw.bin --start 0x0A000 --bytes 0x4A421 --stats
uv run python -m aeon.targets fw.bin --start 0x0A000 --bytes 0x4A421  # correctness
uv run python -m aeon.roundtrip fw.bin --start 0x0A000 --bytes 0x4A421
uv run python -m aeon.memmap fw.bin --start 0x0A000 --bytes 0x4A421
uv run ruff format . && uv run ruff check . && uv run pytest
```
