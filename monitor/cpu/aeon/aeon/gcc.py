"""Compile C for the AEON R2 with GCC's OpenRISC 1000 backend, run in a container.

`or1k-elf-gcc` (Debian's `gcc-or1k-elf`, 14.2 when written) runs in the image built from
`toolchain/Dockerfile`; `compile` returns the assembly it prints, which
`aeon.openrisc.link` translates and places. Results are cached by the hash of the
sources, the flags and the Dockerfile, so tests and builds rerun without the container.

The flags (`FLAGS`): size first, since code past the 8 KB cache is fetched from flash at
~27 cycles a byte (measured on the HP M27f); the AEON's hardware multiply,
divide, sign extension, immediate compares and shifts; no conditional move (`aeon.openrisc`
does not translate it), no jump tables, no position independence, no common symbols; no store
merging, which would assume OpenRISC's big-endian byte order (`aeon.openrisc`); and loop
idioms are not turned into calls of `memset` or `memcpy` (the program brings its own).

GCC also merges tests of neighbouring fields (`a->x || a->y`) into one wider read, at their
big-endian places, and has no flag against it. It says so in its dump (BIT_FIELD_REF), so
`compile` refuses a source where it did: join such tests with `|`. And it may put a word by on the stack and read a part of it back,
from the part's big-endian place: `compile` refuses that too (`split_spills`).
"""

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parents[1] / "toolchain" / "Dockerfile"
IMAGE = "aeon-or1k-gcc"  # tagged with its Dockerfile's hash (image)
CACHE = Path.home() / ".cache" / "aeon-gcc"
FLAGS = (
    "-Os",
    "-std=c11",
    "-ffreestanding",
    "-mhard-mul",
    "-mhard-div",
    "-msext",
    "-msfimm",
    "-mshftimm",
    "-fno-jump-tables",
    "-fno-pic",
    "-fno-common",
    "-fno-store-merging",
    "-fno-tree-loop-distribute-patterns",
    "-fdump-tree-optimized",
    "-Wall",
    "-Wextra",
    "-Werror",
)


class CompileError(Exception):
    """GCC refused the source, its messages the text; or reads the AEON would get wrong (`merged_reads`, `split_spills`)."""


def merged_reads(dump: str) -> list[str]:
    """The functions of GCC's optimized dump that read several fields as one, each with the statement."""
    found, function = [], ""
    for line in dump.splitlines():
        if line.startswith(";; Function "):
            function = line.split()[2]
        elif "BIT_FIELD_REF" in line:
            found.append(f"{function}: {line.strip()}")
    return found


_STACK = re.compile(r"\s*l\.(sw|sh|sb|lwz|lhz|lhs|lbz|lbs)\s+(?:r\d+, )?(\d+)\(r1\)")
_FRAME = re.compile(r"\s*l\.addi\s+r1, r1, -(\d+)")
_WIDTH = {"w": 4, "h": 2, "b": 1}


def split_spills(asm: str) -> list[str]:
    """The reads of a part of a word that GCC had put by on the stack, or that a caller passed there, by function: it takes the
    part from its big-endian place, where the AEON, little-endian, has another part of the word (aeon.openrisc). Nothing in the
    C shows it."""
    found, function, wrote, reads, frame = [], "", {}, [], 0

    def close():
        for at, width, line in reads:
            if (
                at >= frame
                or any(wrote.get(at - k) == 4 for k in range(4 - width + 1))
                and wrote.get(at) != width
            ):
                found.append(f"{function}: {line}")

    for line in asm.splitlines():
        if re.match(r"[A-Za-z_][\w.]*:", line):
            close()
            function, wrote, reads, frame = line.rstrip(":"), {}, [], 0
        elif not frame and (m := _FRAME.match(line)):
            frame = int(m[1])
        elif m := _STACK.match(line):
            op, at = m[1], int(m[2])
            width = _WIDTH[op[1]]
            if op[0] == "s":
                wrote[at] = max(width, wrote.get(at, 0))
            elif width < 4:
                reads.append((at, width, line.strip()))
    close()
    return found


def whole_reads(compiled: dict[str, str]) -> dict[str, str]:
    """The assembly, if split_spills finds nothing in it."""
    if split := [f"{name}: {s}" for name, asm in compiled.items() for s in split_spills(asm)]:
        raise CompileError(f"parts of words read back from the stack: {split}")
    return compiled


def available() -> bool:
    """Whether a container runtime is here to run the compiler."""
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], check=False, capture_output=True).returncode == 0


def image() -> str:
    """The compiler's image, built if it is not here. Its tag is the hash of the Dockerfile, so a changed one is never run under the
    old one's name."""
    name = f"{IMAGE}:{hashlib.sha256(DOCKERFILE.read_bytes()).hexdigest()[:12]}"
    have = subprocess.run(["docker", "image", "inspect", name], check=False, capture_output=True)
    if have.returncode != 0:
        build = ["docker", "build", "-q", "-t", name, str(DOCKERFILE.parent)]
        run = subprocess.run(build, check=False, capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"the compiler's image was not built: {run.stderr}")
    return name


def compile(sources: dict[str, str], headers: dict[str, str] | None = None) -> dict[str, str]:
    """Each C file in `sources` (name -> text, with `headers` beside them) as OpenRISC
    assembly (name -> text). Raises CompileError with GCC's messages."""
    headers = headers or {}
    key = hashlib.sha256(
        json.dumps([sorted(sources.items()), sorted(headers.items()), FLAGS]).encode()
        + DOCKERFILE.read_bytes()
    ).hexdigest()
    cached = CACHE / f"{key}.json"
    if cached.exists():
        return whole_reads(json.loads(cached.read_text()))
    compiler = image()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, text in {**sources, **headers}.items():
            (root / name).write_text(text)
        cmd = " && ".join(
            f"or1k-elf-gcc {' '.join(FLAGS)} -S -o {Path(n).stem}.s {n}" for n in sources
        )
        run = subprocess.run(
            ["docker", "run", "--rm", "-v", f"{root}:/src", compiler, "sh", "-c", cmd],
            check=False,
            capture_output=True,
            text=True,
        )
        if run.returncode != 0:
            raise CompileError(run.stderr or run.stdout)
        for n in sources:
            (dump,) = root.glob(f"{n}.*.optimized")
            if merged := merged_reads(dump.read_text()):
                raise CompileError(f"{n}: fields read as one, in big-endian order: {merged}")
        out = {n: (root / f"{Path(n).stem}.s").read_text() for n in sources}
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(out))
    return whole_reads(out)
