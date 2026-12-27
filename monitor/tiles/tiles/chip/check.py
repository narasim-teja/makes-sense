"""That chip.h holds what the C reads and nothing else: a name no file reads any more would go stale unseen."""

import re
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path


def names(chip_h: str) -> set[str]:
    return set(re.findall(r"^#define (\w+)", chip_h, re.MULTILINE))


def unread(
    chip_h: str, units: Iterable[Path], include: Sequence[Path], work: Path, cc: str
) -> set[str]:
    """The macros of chip.h that none of these C files uses, itself or through its headers, by the compiler's own count: names are
    pasted together in the C, so no search of its text would do. work: an empty folder."""
    lines = chip_h.replace("#pragma once\n", "").splitlines()
    (work / "chip.h").write_text("")
    main, stale = work / "main.c", names(chip_h)
    for unit in units:
        main.write_text("\n".join([*lines, f'#include "{unit}"']) + "\n")
        those = [f"-I{d}" for d in (work, *include, unit.parent)]
        run = subprocess.run(
            [cc, "-std=c11", "-fsyntax-only", "-Wunused-macros", *those, str(main)],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        if run.returncode:
            raise ValueError(f"{unit.name}: {run.stderr[-2000:]}")
        at = [
            int(n)
            for n in re.findall(r"main\.c:(\d+):(?:\d+:)? warning: macro .*not used", run.stderr)
        ]
        stale &= names("\n".join(lines[n - 1] for n in at))
    return stale
