"""The bootloader maps the image at a fixed offset and starts it unchecked."""

import pytest
from aeon.encoding import Flow
from aeon.memory import access
from aeon.targets import check_image
from aeon.values import constant
from mt9700 import riu

from hp_m27f.boot import CODE, IMI, MAIN, SPI_BASE, SPI_BASE_REGS, SWITCH, bootloader
from hp_m27f.image import LOAD_OFFSET, RESET


@pytest.fixture(scope="module")
def boot(dump):
    return bootloader(dump)


def test_its_code_regions_hold_code_only(boot):
    for start, end in CODE:
        assert check_image(boot.bytes, start, end - start).rate == 1.0


def test_reset_starts_main_and_the_switch_is_a_function(boot):
    assert boot.handlers >= {MAIN}
    assert SWITCH in boot.program.functions  # found by structure: no call reaches it


def test_main_runs_the_switch_from_imi(boot):
    p = boot.program
    calls = [(ins, regs) for ins, regs in p.specialize(MAIN, {}) if ins.flow is Flow.CALL_REG]
    ins, regs = calls[-1]
    assert constant(regs, ins.values["A"]) == IMI


def test_the_spi_base_is_only_ever_moved_by_the_load_offset(boot):
    p = boot.program
    stores = []
    for f in p.functions:
        listing = p.specialize(f, {})
        for k, (ins, regs) in enumerate(listing):
            a = access(ins, regs)
            if a is not None and a.store and a.address == SPI_BASE:
                stores.append((listing[k - 1][0], ins))
    ((add, store),) = stores
    assert add.mnemonic == "bg.addi" and add.values["s"] == LOAD_OFFSET
    assert add.values["D"] == add.values["A"] == store.values["B"]


def test_the_switch_writes_the_base_registers_then_jumps_to_reset(boot):
    listing = boot.program.specialize(SWITCH, {})
    offsets = {ins.values["o"] for ins, _ in listing if ins.mnemonic == "bg.sh"}
    assert offsets == {riu.bus_address(r) - riu.RIU_BASE for r in SPI_BASE_REGS}
    jumps = [(i, r) for i, r in listing if i.flow is Flow.JUMP_REG and i.values["A"] != 9]
    assert [constant(r, i.values["A"]) for i, r in jumps] == [RESET]


def test_no_known_address_it_touches_is_in_the_image(boot, dump):
    p = boot.program
    for f in p.functions:
        for ins, regs in p.specialize(f, {}):
            a = access(ins, regs)
            if a is not None and a.address is not None:
                assert not LOAD_OFFSET <= a.address < len(dump), (hex(f), str(ins))
