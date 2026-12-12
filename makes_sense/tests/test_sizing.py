"""The board sizing (firmware/sizing.py): its byte counts against the exporter and real builds, and its choice."""

from __future__ import annotations

import tomllib

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from makes_sense.firmware.sizing import BOARDS, engine_ram, judge, packed_bytes  # noqa: E402
from makes_sense.student import export  # noqa: E402
from makes_sense.student.arch import SIZES, config  # noqa: E402

KEYCHRON = tomllib.loads((BOARDS / "keychron_v1_ansi_encoder" / "device.toml").read_text())
# The Keychron's shipping build with the S0 student (build.py's fit report), and a build of the same firmware
# whose engine was sized for 6 layers of MLP width 96: its RAM was 57,460 bytes.
FIT = {"model_bytes": 36_060, "flash_bytes": 124_736, "ram_bytes": 50_476}
MEASURED_RAM_6_LAYERS_96 = 57_460


@pytest.mark.parametrize("size", ["S0", "S1"])
def test_packed_bytes_are_what_the_exporter_writes(size):
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**config(size)))
    width, layers, _, hidden = SIZES[size]
    assert packed_bytes(width, layers, hidden) == len(export.pack(model, export.quantized(model)))


def test_engine_memory_follows_the_shape_a_build_measured():
    grown = engine_ram(24, 6, 96) - engine_ram(24, 5, 64)
    assert FIT["ram_bytes"] + grown == MEASURED_RAM_6_LAYERS_96


def test_the_keychron_holds_the_keyboards_student_and_no_larger_one():
    verdicts = {v.size: v for v in judge(KEYCHRON, FIT)}
    assert not verdicts["S0"].misses and verdicts["S0"].flash_bytes == FIT["flash_bytes"]
    assert verdicts["S0"].ms_per_step == pytest.approx(KEYCHRON["ms_per_step"])
    assert all(verdicts[size].misses for size in ("S1", "S2", "S3", "S4"))
    assert any(miss.startswith("MKS1") for miss in verdicts["S2"].misses)


def test_a_board_never_timed_passes_no_size():
    untimed = {k: v for k, v in KEYCHRON.items() if k != "fix_ms"}
    assert all("time per step unknown" in v.misses for v in judge(untimed, FIT))
