"""Build the keyboard's firmware for a device, and check that it fits.

    python -m makes_sense.firmware.build setup                                  # once: QMK and ARM's compiler
    python -m makes_sense.firmware.build build --board keychron_v1_ansi_encoder --model student.bin \
        --words words.txt --guard guard.bin [--debug] [--word-count N]

`setup` fetches QMK at QMK_COMMIT (with only the submodules that commit names) and ARM's GNU toolchain into this
folder; neither is part of the repository, and each gets its name only once whole. `build` writes the packed model,
the board's share of the word list (device.toml's `words`, most frequent first) and the packed guard as C; puts the
board's keymap and the keyboard's sources in a QMK keymap folder; builds it; and holds the result to the
board's device.toml: the firmware's flash (code, constants and initial data) must fit the usable flash, and its RAM
(data, zeroed memory and the fixed stacks) must fit the chip's RAM. `--debug` adds QMK's console, on which the
keyboard prints each decision it makes (`qmk console` reads it), to any board; `--word-count` lets such a build give
up words for it. It never flashes a keyboard.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from collections.abc import Callable
from pathlib import Path

from makes_sense.student import packed_words

HERE = Path(__file__).parent
QMK_COMMIT = "80973aa0b5413e9a5bbbf9293507f39e870f9aa3"
GCC = "14.2.rel1"
QMK = Path(os.environ.get("MAKES_SENSE_QMK", HERE / "qmk_firmware"))
TOOLCHAIN = Path(os.environ.get("MAKES_SENSE_TOOLCHAIN", HERE / "toolchain"))
KEYMAP = "makes_sense"
SOURCES = [
    "engine/model.c",
    "engine/model.h",
    "engine/ms_math.h",
    "keyboard/guard.c",
    "keyboard/guard.h",
    "keyboard/keyboard.c",
    "keyboard/keyboard.h",
    "keyboard/rules.h",
    "keyboard/secrets.c",
    "keyboard/secrets.h",
    "keyboard/symbols.h",
    "keyboard/words.c",
    "keyboard/words.h",
    "qmk/ms_qmk.c",
    "qmk/ms_qmk.h",
]


def _run(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def _install(folder: Path, fill: Callable[[Path], None]) -> None:
    """Make `folder` with `fill`, unless it is there. It gets its name only once whole, so a setup that was stopped
    leaves nothing that looks ready."""
    if folder.exists():
        return
    partial = folder.with_name(f"{folder.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    fill(partial)
    partial.rename(folder)


def _fetch_qmk(folder: Path) -> None:
    _run("git", "init", "-q", cwd=folder)
    _run("git", "remote", "add", "origin", "https://github.com/qmk/qmk_firmware.git", cwd=folder)
    _run("git", "fetch", "-q", "--depth", "1", "origin", QMK_COMMIT, cwd=folder)
    _run("git", "checkout", "-q", "FETCH_HEAD", cwd=folder)
    _run("git", "submodule", "update", "-q", "--init", "--recursive", "--depth", "1", cwd=folder)


def _fetch_toolchain(folder: Path) -> None:
    host = {
        ("Darwin", "arm64"): "darwin-arm64",
        ("Darwin", "x86_64"): "darwin-x86_64",
        ("Linux", "x86_64"): "x86_64",
        ("Linux", "aarch64"): "aarch64",
    }[(platform.system(), platform.machine())]
    name = f"arm-gnu-toolchain-{GCC}-{host}-arm-none-eabi.tar.xz"
    archive = folder / name
    urllib.request.urlretrieve(f"https://developer.arm.com/-/media/Files/downloads/gnu/{GCC}/binrel/{name}", archive)
    _run("tar", "xf", str(archive), "-C", str(folder), "--strip-components", "1")
    archive.unlink()


def setup() -> None:
    _install(QMK, _fetch_qmk)
    _install(TOOLCHAIN, _fetch_toolchain)
    sys.stdout.write(f"ready: QMK at {QMK}, toolchain at {TOOLCHAIN}\n")


# What a build places in flash, and what it holds in RAM, on any chip the boards use (a section a chip lacks counts
# 0). ChibiOS gives whatever RAM is left to `.heap`, which QMK does not use, so the heap is free room, not use; the
# stacks are fixed and counted. The RP2040 adds its boot block, the second core's stacks and a small RAM bank.
FLASH_SECTIONS = (".boot2", ".vectors", ".text", ".rodata", ".ARM.exidx", ".data")
RAM_SECTIONS = (".mstack", ".pstack", ".c1_mstack", ".c1_pstack", ".ram4", ".data", ".bss")


def sections_of(elf: Path) -> dict[str, int]:
    """Each section of the firmware and its size in bytes."""
    lines = subprocess.run(
        [str(TOOLCHAIN / "bin" / "arm-none-eabi-size"), "-A", str(elf)], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return {
        parts[0]: int(parts[1]) for parts in (line.split() for line in lines) if len(parts) == 3 and parts[1].isdigit()
    }


def c_array(name: str, packed: bytes, origin: str) -> str:
    """Packed bytes as a C array the firmware reads in place, from flash."""
    rows = [", ".join(str(b) for b in packed[i : i + 24]) for i in range(0, len(packed), 24)]
    body = ",\n    ".join(rows)
    return (
        f"// Generated by makes_sense/firmware/build.py from {origin}. Do not edit.\n"
        "#include <stdint.h>\n\n"
        f"const uint8_t {name}[{len(packed)}] __attribute__((aligned(4))) = {{\n    {body}\n}};\n"
    )


def packed_word_list(words: Path, count: int) -> bytes:
    """The first `count` words of words.txt (most frequent first), packed as the keyboard reads them."""
    return packed_words.pack(packed_words.first_words(words, count))


def engine_sizes(model: bytes) -> dict[str, int]:
    """The engine's compile-time shape for a packed student (MKS1: width, layers and MLP width at bytes 5, 6, 8), so
    the working memory is sized for the student the build carries, not for the keyboard's own."""
    if model[:4] != b"MKS1":
        raise SystemExit("the model is not a packed student (student/export.py)")
    return {"MS_MAX_WIDTH": model[5], "MS_MAX_LAYERS": model[6], "MS_MAX_HIDDEN": model[8]}


def build(
    board: str, model: Path, words: Path, guard: Path, debug: bool = False, word_count: int | None = None
) -> dict:
    device = tomllib.loads((HERE / "boards" / board / "device.toml").read_text())
    if not (QMK.exists() and TOOLCHAIN.exists()):
        raise SystemExit("run `python -m makes_sense.firmware.build setup` first")
    out = HERE / "build" / board
    out.mkdir(parents=True, exist_ok=True)
    keymap = QMK / "keyboards" / device["qmk_keyboard"] / "keymaps" / KEYMAP
    shutil.rmtree(keymap, ignore_errors=True)
    keymap.mkdir(parents=True)
    for path in (HERE / "boards" / board / "keymap").iterdir():
        shutil.copy(path, keymap)
    for source in SOURCES:
        shutil.copy(HERE / source, keymap)
    model_bytes = model.read_bytes()
    with (keymap / "config.h").open("a") as config:  # QMK includes the keymap's config.h in every source
        config.write("".join(f"\n#define {name} {value}" for name, value in engine_sizes(model_bytes).items()) + "\n")
        if debug:
            config.write("#define KB_TRACE\n")  # keyboard.h: report each decision, on QMK's console here
    word_count = device["words"] if word_count is None else word_count
    packed = {
        "ms_model_data": (model_bytes, "the exported student"),
        "ms_words_data": (packed_word_list(words, word_count), f"the {word_count:,} most frequent words"),
        "ms_guard_data": (guard.read_bytes(), "the packed guard"),
    }
    for name, (data, origin) in packed.items():
        (keymap / f"{name}.c").write_text(c_array(name, data, origin))

    env_path = f"{TOOLCHAIN / 'bin'}:{Path.home() / '.local' / 'bin'}:{os.environ['PATH']}"
    target = f"{device['qmk_keyboard']}:{KEYMAP}"
    log = out / "build.log"
    with log.open("w") as f:
        result = subprocess.run(
            ["make", target, "SKIP_GIT=yes", *(["CONSOLE_ENABLE=yes"] if debug else [])],
            cwd=QMK,
            stdout=f,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PATH": env_path},
        )
    stem = f"{device['qmk_keyboard'].replace('/', '_')}_{KEYMAP}"
    image = device.get("firmware_format", "bin")  # an RP2040 build makes a .uf2
    elf, binary = QMK / ".build" / f"{stem}.elf", QMK / ".build" / f"{stem}.{image}"
    if result.returncode or not binary.exists():
        text = log.read_text(errors="replace")
        if "cannot move location counter backwards" in text or "overflowed by" in text:
            raise SystemExit(f"{board}: the firmware does not fit the chip's memory (the linker ran out); see {log}")
        raise SystemExit(f"the build failed; see {log}")
    sections = sections_of(elf)
    flash = sum(sections.get(name, 0) for name in FLASH_SECTIONS)
    ram = sum(sections.get(name, 0) for name in RAM_SECTIONS)
    report = {
        "board": board,
        "debug": debug,
        "model_bytes": len(packed["ms_model_data"][0]),
        "words": word_count,
        "words_bytes": len(packed["ms_words_data"][0]),
        "guard_bytes": len(packed["ms_guard_data"][0]),
        "flash_bytes": flash,
        "flash_budget": device["usable_flash_bytes"],
        "ram_bytes": ram,
        "ram_budget": device["ram_bytes"],
    }
    report["fits"] = report["flash_bytes"] <= report["flash_budget"] and report["ram_bytes"] <= report["ram_budget"]
    name = f"makes-sense-{board}{'-debug' if debug else ''}"
    shutil.copy(binary, out / f"{name}.{image}")
    (out / f"{name}-fit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    b = sub.add_parser("build")
    b.add_argument("--board", default="keychron_v1_ansi_encoder")
    b.add_argument("--model", type=Path, required=True, help="the packed student (student/export.py)")
    b.add_argument("--words", type=Path, required=True, help="words.txt, most frequent first (student/wordlist.py)")
    b.add_argument("--guard", type=Path, required=True, help="the packed guard (student/hashed_guard.py pack)")
    b.add_argument("--debug", action="store_true", help="add QMK's console and print each decision on it")
    b.add_argument("--word-count", type=int, help="words to pack in place of the board's own count (device.toml)")
    args = parser.parse_args(argv)
    if args.command == "setup":
        setup()
        return
    report = build(args.board, args.model, args.words, args.guard, args.debug, args.word_count)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    if not report["fits"]:
        raise SystemExit(f"{args.board}: the firmware does not fit its device (see the build's -fit.json)")


if __name__ == "__main__":
    main()
