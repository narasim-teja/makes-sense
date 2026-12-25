"""The board sizing (firmware/sizing.py): its byte counts against the exporter and real builds, and its choice."""

from __future__ import annotations

import tomllib

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from makes_sense.firmware.compile import choose, train_command  # noqa: E402
from makes_sense.firmware.sizing import BOARDS, UNTIMED, engine_ram, judge, packed_bytes  # noqa: E402
from makes_sense.student import export  # noqa: E402
from makes_sense.student.arch import SIZES, config  # noqa: E402
from makes_sense.student.training import RECIPES  # noqa: E402

KEYCHRON = tomllib.loads((BOARDS / "keychron_v1_ansi_encoder" / "device.toml").read_text())
# An early build of the Keychron's firmware with the S0 student (build.py's fit report), and a build of the same
# firmware whose engine was sized for 6 layers of MLP width 96: its RAM was 57,460 bytes.
FIT = {"model_bytes": 36_060, "flash_bytes": 124_736, "ram_bytes": 50_476}
MEASURED_RAM_6_LAYERS_96 = 57_460
PI60 = tomllib.loads((BOARDS / "1upkeyboards_pi60_rgb" / "device.toml").read_text())
# The RP2040 board's builds: with the S0 student, and with a trained S1 (flash and RAM as build.py reported them).
PI60_FIT_S0 = {"model_bytes": 36_060, "flash_bytes": 131_092, "ram_bytes": 58_080}
PI60_BUILT_S1 = {"flash_bytes": 263_848, "ram_bytes": 102_904}
TIMING = ("ms_per_step", "fix_ms", "suggest_ms")


@pytest.mark.parametrize("size", ["S0", "S1"])
def test_packed_bytes_are_what_the_exporter_writes(size):
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**config(size)))
    width, layers, _, hidden = SIZES[size]
    assert packed_bytes(width, layers, hidden) == len(export.pack(model, export.quantized(model)))


def test_a_student_whose_rows_do_not_split_into_fours_is_refused():
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**{**config("S0"), "intermediate_size": 62}))
    with pytest.raises(ValueError, match="four numbers at a time"):
        export.pack(model, export.quantized(model))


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


def test_a_second_chip_is_predicted_to_the_byte_from_one_build():
    verdicts = {v.size: v for v in judge(PI60, PI60_FIT_S0)}
    assert (verdicts["S1"].flash_bytes, verdicts["S1"].ram_bytes) == tuple(PI60_BUILT_S1.values())
    assert verdicts["S1"].misses == (UNTIMED,)  # fits its memory, but nobody has timed it
    assert any(miss.startswith("MKS1") for miss in verdicts["S2"].misses)
    assert any(miss.startswith("RAM") for miss in verdicts["S3"].misses)


@pytest.mark.parametrize("board", sorted(p.name for p in BOARDS.iterdir() if (p / "device.toml").exists()))
def test_every_board_states_its_budgets_and_is_timed_all_or_not_at_all(board):
    device = tomllib.loads((BOARDS / board / "device.toml").read_text())
    for key in ("name", "qmk_keyboard", "usable_flash_bytes", "ram_bytes", "words", "fix_budget_ms"):
        assert key in device, f"{board} has no {key}"
    assert len({key in device for key in TIMING}) == 1, f"{board} states only part of its timing"
    assert (BOARDS / board / "keymap" / "keymap.c").exists()


def test_the_chain_picks_a_timed_boards_size_and_an_untimed_one_only_by_memory():
    assert choose(judge(KEYCHRON, FIT), by_memory=False) == "S0"
    assert choose(judge(PI60, PI60_FIT_S0), by_memory=False) is None
    assert choose(judge(PI60, PI60_FIT_S0), by_memory=True) == "S1"  # S2 fits memory but cannot be packed


def test_the_chain_trains_each_size_with_its_own_recipe():
    assert RECIPES.keys() == SIZES.keys()
    command = train_command("S1", "me/data", "me/bucket")
    overrides = command[command.index("--overrides") + 1]
    assert command[command.index("--size") + 1] == "S1" and "--windows" in command
    assert "--max_steps=24000" in overrides and "--learning_rate=0.002" in overrides
