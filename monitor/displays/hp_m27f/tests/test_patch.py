"""The patch is well-formed and touches nothing else, runs on every pass of the main loop, and refuses any flash it was not
built for."""

import dataclasses
import hashlib
import sys

import pytest
from aeon import decode_region, gcc
from aeon.assembler import split
from aeon.encoding import Flow
from aeon.memmap import pair_constants
from aeon.memory import accesses
from aeon.targets import check_image
from aeon.values import falls_through
from tiles.chip import blob

from hp_m27f import access as registers
from hp_m27f import display, far, firmware, mailbox, patch, stub
from hp_m27f.__main__ import main
from hp_m27f.image import CODE, LOAD_OFFSET, Image

STUB_FILE = stub.STUB + LOAD_OFFSET
MAIN_LOOP = 0x231DC  # start calls it once; it never returns


def successors(body: list) -> dict[int, list[int]]:
    """Each instruction's successors inside one function: fall-through (calls
    return) and pc-relative branch and jump targets."""
    inside = {ins.addr for ins in body}
    out = {}
    for ins in body:
        nxt = [ins.addr + ins.length] if falls_through(ins) and ins.flow is not Flow.JUMP else []
        if ins.flow in (Flow.BRANCH, Flow.JUMP):
            nxt += list(ins.targets)
        out[ins.addr] = [a for a in nxt if a in inside]
    return out


def has_cycle(graph: dict[int, list[int]], removed: set[int]) -> bool:
    """Whether the graph, without the removed nodes, has a cycle."""
    state = {}  # 1: on the stack, 2: done
    for root, nexts in graph.items():
        if root in removed or root in state:
            continue
        stack = [(root, iter(nexts))]
        state[root] = 1
        while stack:
            node, it = stack[-1]
            for nxt in it:
                if nxt in removed:
                    continue
                if state.get(nxt) == 1:
                    return True
                if nxt not in state:
                    state[nxt] = 1
                    stack.append((nxt, iter(graph[nxt])))
                    break
            else:
                state[node] = 2
                stack.pop()
    return False


# The hooks and where the stub goes, in the dump.


def test_each_hook_is_a_call_of_the_target(dump):
    for hook, expected in firmware.HOOKS.items():
        at = hook + LOAD_OFFSET
        assert dump[at : at + 4] == expected
        ins = next(decode_region(expected, 0, base=hook))
        assert ins.flow is Flow.CALL and ins.targets[0] == firmware.TARGET
        assert ins.length == 4  # a bg.jal, so the retarget is a 4-byte swap


def test_the_hooks_are_every_call_of_the_target(image):
    sites = image.program.call_sites[firmware.TARGET]
    assert sorted(s.ins.addr for s in sites) == sorted(firmware.HOOKS)
    assert firmware.TARGET not in image.program.indirect_entries  # no call by pointer either
    assert {image.program.function_of(h) for h in firmware.HOOKS} == {MAIN_LOOP}


def test_every_pass_of_the_main_loop_goes_through_a_hook(image):
    graph = successors(image.program.body(MAIN_LOOP))
    assert has_cycle(graph, set())  # the loop is there
    assert not has_cycle(graph, set(firmware.HOOKS))  # and cannot go round without a hook


def test_the_stub_sector_is_zero_and_between_code_the_cpu_runs(dump, image):
    span = patch.sectors(STUB_FILE, len(stub.mailbox_stub()))
    assert span == range(0x9000, 0xA000)
    assert set(dump[span.start : span.stop]) == {0x00}
    lo, hi = span.start - LOAD_OFFSET, span.stop - LOAD_OFFSET
    assert max(end for _, end in image.vectors.values()) <= lo and hi <= CODE[0]


def test_no_instruction_refers_to_the_stub_sector(image):
    span = patch.sectors(STUB_FILE, len(stub.mailbox_stub()))
    inside = range(span.start - LOAD_OFFSET, span.stop - LOAD_OFFSET)
    program = image.program
    for f in program.functions:
        body = program.body(f)
        assert not [p for p in pair_constants(body) if p.value in inside]
        assert not [a for a in accesses(body) if a.address in inside]
        assert not [i for i in body if any(t in inside for t in i.targets)]


def test_no_resolved_firmware_access_touches_the_pass_count(image):
    pair = {mailbox.COUNTER, mailbox.COUNTER + 1}  # its 16-bit register
    hits = [a for a in registers.accesses(image.program) if a.reg & 0x7FFFFF in pair]
    assert hits == []


# The code the patch writes.


@pytest.mark.parametrize("hook", sorted(firmware.HOOKS))
def test_a_retargeted_hook_calls_the_stub(hook):
    code = patch.retargeted(hook)
    ins = next(decode_region(code, 0, base=hook))
    assert ins.flow is Flow.CALL and ins.targets[0] == stub.STUB
    assert len(code) == 4  # same size: no following bytes move


def test_the_stub_is_the_one_that_has_run_on_a_monitor():
    """Byte for byte: a stub that differs is untried, whatever the tests say of it."""
    code = stub.mailbox_stub()
    assert len(code) == 4031
    assert hashlib.sha256(code).hexdigest().startswith("89f21f0bfac0a79215819099a1e2adbc")


@pytest.mark.parametrize("addr", [0xA0203B7C, 0xA0208000, 0xA020FFFF, 0xA0200000])
def test_an_address_splits_into_movhi_and_a_signed_offset(addr):
    hi, lo = split(addr)
    assert -0x8000 <= lo < 0x8000 and ((hi << 16) + lo) & 0xFFFFFFFF == addr


# The patched image.


def test_the_patch_changes_only_the_calls_and_the_stub(dump):
    out = patch.patched(dump)
    assert len(out) == len(dump)
    edits = patch.changes(stub.mailbox_stub())
    expected = bytearray(dump)
    for off, data in edits:
        expected[off : off + len(data)] = data
    assert out == bytes(expected)  # and nothing else changed
    sites = [*firmware.HOOKS, *firmware.KEY_HOOKS, *firmware.FONT_HOOKS]
    assert [off for off, _ in edits] == [*sorted(s + LOAD_OFFSET for s in sites), STUB_FILE]


def test_the_patched_image_still_decodes_and_its_new_branches_land(dump, image):
    out = Image(patch.patched(dump)).bytes
    r = check_image(out, CODE[0], CODE[1] - CODE[0])
    assert r.checked > 20_000 and r.misses == []
    to = {s: stub.STUB for s in firmware.HOOKS}
    to |= {s: h.at for h in stub.ROUTINES for s in h.sites}
    for site, target in to.items():
        ins = next(decode_region(out, site, count=1))
        assert ins.flow is Flow.CALL and ins.targets == (target,)
    assert firmware.TARGET in image.program.functions


# What `patched` refuses.


def test_patched_refuses_a_flash_that_is_not_the_whole_chip(dump):
    with pytest.raises(ValueError, match="not the chip's"):
        patch.patched(dump[: patch.FLASH_SIZE // 2])


@pytest.mark.parametrize(
    "hook", sorted({**firmware.HOOKS, **firmware.KEY_HOOKS, **firmware.FONT_HOOKS})
)
def test_patched_refuses_a_flash_whose_hook_is_not_the_call(dump, hook):
    broken = bytearray(dump)
    broken[hook + LOAD_OFFSET] ^= 0xFF
    with pytest.raises(ValueError, match="hook"):
        patch.patched(bytes(broken))


@pytest.mark.parametrize("at", [LOAD_OFFSET + 0x20000, 0xA2F00])
def test_patched_refuses_another_version_of_the_firmware(dump, at):
    """One byte of its code or its data that is not the one we know, wherever it is."""
    broken = bytearray(dump)
    broken[at] ^= 0x01
    with pytest.raises(ValueError, match="version"):
        patch.patched(bytes(broken))


def test_patched_takes_whatever_the_flash_holds_past_the_image(dump):
    """The monitor's settings are there, and are each monitor's own."""
    other = bytearray(dump)
    other[-1] ^= 0xFF
    assert patch.patched(bytes(other))[-1] == other[-1]


def test_patched_refuses_a_stub_sector_with_anything_in_it(dump):
    broken = bytearray(dump)
    broken[STUB_FILE + patch.SECTOR - 1] = 0x01  # the sector's last byte, past the stub
    with pytest.raises(ValueError, match="not blank"):
        patch.patched(bytes(broken))


def test_patched_refuses_a_stub_outside_the_gap_before_the_code(dump, monkeypatch):
    moved = [dataclasses.replace(h, at=h.at + 0x9A000) for h in stub.ROUTINES]
    monkeypatch.setattr(stub, "STUB", stub.STUB + 0x9A000)  # past the image
    monkeypatch.setattr(stub, "ROUTINES", moved)
    with pytest.raises(ValueError, match="between the vectors and the code"):
        patch.patched(dump)


def test_a_stub_too_big_for_its_sector_is_refused(dump, monkeypatch):
    monkeypatch.setattr(stub, "mailbox_stub", lambda: bytes(patch.SECTOR + 1))
    with pytest.raises(ValueError, match="must fit"):
        patch.patched(dump)


# Writing it out.


def test_write_patched_writes_a_new_file_and_reports_its_hash(dump, tmp_path):
    source, out = tmp_path / "source.bin", tmp_path / "out.bin"
    source.write_bytes(dump)
    report = patch.write_patched(source, out)
    assert out.read_bytes() == patch.patched(dump)
    assert hashlib.sha256(out.read_bytes()).hexdigest() in report[1]
    for hook, expected in sorted(firmware.HOOKS.items()):
        assert any(f"0x{hook + LOAD_OFFSET:06x}: {expected.hex()} ->" in line for line in report)


def test_write_patched_never_overwrites(dump, tmp_path):
    source, out = tmp_path / "source.bin", tmp_path / "backup.bin"
    source.write_bytes(dump)
    out.write_bytes(dump)
    with pytest.raises(FileExistsError):
        patch.write_patched(source, out)
    assert out.read_bytes() == dump


def test_the_command_writes_the_whole_image_and_never_over_a_file(
    dump, tmp_path, monkeypatch, capsys
):
    """`patch OUT` with nothing else said: the stub, the program and the model the page serves."""
    if not gcc.available():
        pytest.skip("no container runtime for gcc")
    source, out = tmp_path / "firmware.bin", tmp_path / "worlds.bin"
    source.write_bytes(dump)
    monkeypatch.setattr(sys, "argv", ["hp_m27f", "--dump", str(source), "patch", str(out)])
    main()
    program, model = far.build().image, blob.MODEL.read_bytes()
    want = patch.patched(dump, [(stub.FAR_AT, program), (display.BLOB_AT, model)])
    assert out.read_bytes() == want
    printed = capsys.readouterr().out
    crc = int.from_bytes(program[12:16], "little")
    assert f"{len(model)} bytes" in printed and f"{crc:#010x}" in printed
    for path in (out, source):
        monkeypatch.setattr(sys, "argv", ["hp_m27f", "--dump", str(source), "patch", str(path)])
        with pytest.raises(SystemExit):
            main()
        assert "only a new file" in capsys.readouterr().err
    assert (out.read_bytes(), source.read_bytes()) == (want, dump)
