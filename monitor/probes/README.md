# Probes

Small macOS tools that talk to an external monitor over the display cable's
I2C bus (the DDC lines), through the same `IOAVService` calls macOS uses for
brightness. Apple Silicon only.

Build them first. Nothing is in `bin/` until you do:

```
./build.sh      # builds every tool into bin/, and runs none of them
./test.sh       # tests their logic on a pretended monitor; it cannot reach a real one
```

| Tool | What it does |
|---|---|
| `ddcprobe` | Asks each monitor what DDC/CI commands it supports and reads a few values. Sets nothing. |
| `i2cscan` | Lists which I2C addresses each monitor answers on. It only asks for reads, but macOS sends each address one zero byte before it reads. On the HP M27f: 0x37 (DDC/CI), 0x50 (EDID), 0x49 (MStar ISP) and 0x59 (MStar SERDB debug). |
| `serdb` | Reads registers through the SERDB debug port (I2C 0x59) with the monitor's CPU running: `check`, `read <reg> [n] [channel]`, `watch <reg,reg,..> [seconds]`. `run <display> <file>` also writes registers, from a list that `python -m hp_m27f` prints; cutting the power at the cord undoes them (the power button may not: RAM can keep its contents). Never touches flash. |
| `mstar-isp` | Reads the scaler's SPI flash through its ISP bridge (I2C 0x49): `jedec`, `status` (id and block protection), `dump <out.bin> [size-KB]`, `read1 [n]` (one read, to test a size). **`scratch` and `write` write the flash: see below.** |

`serdb` and `mstar-isp` use a display only if exactly one has the right name in
its EDID. If none has it, or two do, they stop and list what they found. The
commands that write take the name as their first argument: `scratch`, `write` and
`serdb run`. The others use `HP M27f FHD`, or the name in `MSTAR_DISPLAY`:

```
MSTAR_DISPLAY="its name" bin/mstar-isp dump firmware.bin
```

`dump` reads the flash's size from its id. If the id does not say, it stops, and
you give the size in KB after the file. A dump never replaces a file.

`serdb run` reads the whole file before it sends anything, and refuses it if one
line is wrong. It stops at the first step that fails, a read included, and exits 1.

On the one Mac tried, the HP M27f answered DDC/CI and ISP on the built-in HDMI
port, and through a USB-C adapter gave only its EDID.

Every `mstar-isp` mode, the reading ones too, freezes the picture until the
scaler resets at the end. A full 1 MB dump takes about 6 min 40 s (measured on
the HP M27f, 256-byte reads). If the picture stays frozen after a read, turn the
monitor off and on at its power cord.

The ISP framing follows flashrom's `mstarddc_spi` (GPL-2.0), reimplemented here;
`logic/isp.swift` says what it takes from it.

## Where things are

- `mstar-isp.swift`, `serdb.swift`, `ddcprobe.swift` and `i2cscan.swift` are the tools.
- `shared/display.swift` finds the displays and holds the `IOAVService` calls. Only it reaches a monitor.
- `logic/` is everything else: the command lines, the checks before a write, the two protocols.
- `tests/` runs `logic/` on a pretended monitor. It shows that the tools keep to the protocols as written here, not that a monitor does.

## Before you write a monitor's flash

**Writing a monitor's flash can brick it.** Only the HP M27f has been written
with `write`. Another monitor, or another version of the M27f's firmware, may
behave differently. You do this at your own risk, on a monitor that is yours.

1. **Dump the flash first, and verify the dump.** Dump it twice and compare the
   two files. Keep a copy somewhere safe: it is the only way back.

   ```
   bin/mstar-isp dump first.bin
   bin/mstar-isp dump second.bin
   cmp first.bin second.bin      # prints nothing if they are the same
   ```

2. **Know the other way in.** The ISP bridge is in the scaler's hardware, so a
   bad image can be written back over the same cable, but only while the Mac
   still sees the monitor and reads its name. If it does not, the way back is a
   flash clip and a programmer on the chip itself.
3. **Do not unplug the monitor or the cable, or let the Mac sleep, during a write.**

`scratch <display> <addr>` proves the write path on one 4 KB sector. It refuses a
sector that is not blank, writes a pattern, verifies it and erases it back.

`write <display> <image> <reference> <floor> [--any]` takes the monitor's name and
two whole-flash files: what you want, and what the flash holds now (your dump).
It writes only the 4 KB sectors where they differ. Before it erases anything it checks that:

- the two files are the same size, and that is the size of the flash chip;
- no sector to be written is below `floor`, an address in hex. Put the end of
  the boot code there: on the HP M27f it is `6000`;
- no block of the flash is write-protected;
- every sector to be written can be read, and still holds the reference. A
  sector that already holds the image is skipped. `--any` turns this check off,
  for recovering from a half-finished write.

It does not check that the image is a good one. Then it erases each sector,
checks it is blank, programs it, reads it back and compares, with three tries.

If a sector fails all three, it puts the reference back in every sector that
does not hold it, one an earlier run wrote included, and resets the scaler. If
that fails too, it stops with the scaler still in ISP and **prints the undo
command**, with the display's name and the full path of every file. In ISP the
tool cannot find the monitor again, so turn the monitor off and on at its power
cord first, then run that command.

To undo a write that worked, swap the two files:

```
bin/mstar-isp write "HP M27f FHD" patched.bin first.bin 6000    # the write
bin/mstar-isp write "HP M27f FHD" first.bin patched.bin 6000    # its undo
```
