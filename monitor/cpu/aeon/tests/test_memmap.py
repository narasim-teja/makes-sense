"""Memory-map tracer: a movhi + ori/addi pair reconstructs a constant only
while the register provably still holds the high half."""

from aeon import assemble
from aeon.memmap import Region, main, recover_pointers, region_of

REGIONS = [
    Region.parse("0x1F000000:0x20000000:registers"),
    Region.parse("0xB0000000:0xB0010000:RAM"),
]


def constants(src: str) -> list[int]:
    return [p.value for p in recover_pointers(assemble(src), 0)]


def test_movhi_ori_builds_a_constant():
    ptrs = list(recover_pointers(assemble("bg.movhi r4, 0x1f00\nbg.ori r4, r4, 0x1c24"), 0))
    assert [(p.value, p.via) for p in ptrs] == [(0x1F001C24, "movhi+ori")]
    assert region_of(ptrs[0].value, REGIONS) == "registers"


def test_movhi_addi_is_signed():
    assert constants("bg.movhi r5, 0x8001\nbg.addi r5, r5, -16") == [0x80010000 - 16]


def test_every_movhi_width_and_bt_addi():
    assert constants("bn.movhi r6, 0x1fff\nbn.ori r7, r6, 0x10") == [0x1FFF0010]
    assert constants("bt.movhi r3, 0x1f\nbt.addi r3, 4") == [0x1F0004]


def test_every_constant_built_on_a_movhi_counts():
    # r4 keeps its high half for both readers, then is rebuilt in place; the
    # last ori builds 0xB0000070 on that rebuilt value, which the code really does.
    src = "bg.movhi r4, 0xb000\nbg.ori r5, r4, 0x10\nbg.ori r6, r4, 0x20\nbg.ori r4, r4, 0x30\nbg.ori r7, r4, 0x40"
    assert constants(src) == [0xB0000010, 0xB0000020, 0xB0000030, 0xB0000070]


def test_small_immediates_are_not_built_constants():
    assert constants("bg.ori r4, r0, 0x1234\nbn.addi r5, r4, 1") == []


def test_unrelated_register_is_ignored():
    assert constants("bg.movhi r4, 0x1f00\nbg.ori r6, r6, 0x10") == []


def test_intervening_write_breaks_the_pair():
    assert constants("bg.movhi r4, 0x1f00\nbn.lwz r4, 0(r1)\nbg.ori r4, r4, 0x10") == []
    assert constants("bg.movhi r4, 0x1f00\nbt.mov r4, r3\nbg.ori r4, r4, 0x10") == []


def test_control_flow_breaks_the_pair():
    # A call between, or a branch target between (another path joins there).
    assert constants("bg.movhi r4, 0x1f00\nbg.jal 0x100\nbg.ori r4, r4, 0x10") == []
    src = "bg.movhi r4, 0x1f00\njoin: bg.ori r4, r4, 0x10\nbt.j join"
    assert constants(src) == []


def test_store_multiple_is_not_a_movhi():
    # 0x0D is bn.msw; read as a movhi it would seed false constants.
    assert constants("bn.msw 0(r1), r4, 0x0\nbg.ori r4, r4, 0x10") == []


def test_a_region_has_its_addresses_and_no_other():
    assert region_of(0xB0000000, REGIONS) == region_of(0xB000FFFC, REGIONS) == "RAM"
    assert region_of(0xB0010000, REGIONS) == region_of(0x1F000000, []) == "other"


def test_the_command_counts_by_the_regions_it_is_given(tmp_path, monkeypatch, capsys):
    image = tmp_path / "fw.bin"
    image.write_bytes(
        assemble("bg.movhi r4, 0xb000\nbg.ori r4, r4, 0x10\nbg.movhi r5, 0x4000\nbg.ori r5, r5, 4")
    )
    argv = ["memmap", str(image), "--start", "0", "--region", "0xB0000000:0xC0000000:RAM"]
    monkeypatch.setattr("sys.argv", argv)
    main()
    out = capsys.readouterr().out
    assert "recovered 2 built constants" in out
    assert [line.split()[:2] for line in out.splitlines() if "refs" in line] == [
        ["RAM", "1"],
        ["other", "1"],
    ]
