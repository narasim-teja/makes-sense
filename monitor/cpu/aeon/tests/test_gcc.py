"""C compiled by GCC's OpenRISC backend, translated, and run in the emulator: each function
against Python on random inputs. Skips when no container runtime is here."""

import random
from pathlib import Path

import pytest

from aeon import gcc, harness, openrisc

pytestmark = pytest.mark.skipif(not gcc.available(), reason="no container runtime for gcc")

BASE, RAM = 0x100000, range(0x200000, 0x208000)
STACK = RAM.stop - 16
MASK = 0xFFFFFFFF
SOURCE = Path(__file__).with_name("programs.c")


@pytest.fixture(scope="module")
def program() -> openrisc.Linked:
    asm = gcc.compile({"programs.c": SOURCE.read_text()})
    return openrisc.link(asm, base=BASE, ram=range(RAM.start, RAM.start + 0x1000))


def call(program, name, *args, memory=None):
    memory = memory or harness.Memory(program, RAM)
    return harness.call(memory, name, *args, stack=STACK)[0]


def s32(x):
    x &= MASK
    return x - (1 << 32) if x >> 31 else x


def tdiv(a, b):
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def values(seed, n=300):
    rng = random.Random(seed)
    edge = [0, 1, -1, 2, -2, 7, 0x7FFF, -0x8000, 0x7FFFFFFF, -0x7FFFFFFF]
    return edge + [rng.choice([rng.getrandbits(32), rng.randint(-300, 300)]) for _ in range(n)]


def test_division_and_remainder_truncate_toward_zero(program):
    for a in values(1):
        for b in values(2, 20):
            a, b = s32(a), s32(b)
            if b == 0 or (a == -(1 << 31) and b == -1):
                continue
            assert s32(call(program, "tdiv", a, b)) == tdiv(a, b)
            assert s32(call(program, "tmod", a, b)) == a - tdiv(a, b) * b
            if b > 0 and a >= 0:
                assert call(program, "udiv", a, b) == a // b


def test_every_comparison(program):
    def expect(a, b):
        ua, ub = a & MASK, b & MASK
        bits = [a < b, a <= b, a > b, a >= b, a == b, a != b, ua < ub, ua <= ub, ua > ub, ua >= ub]
        return sum(int(x) << k for k, x in enumerate(bits))

    vs = [s32(v) for v in values(3, 60)]
    for a in vs:
        for b in vs[:30]:
            assert call(program, "compares", a, b) == expect(a, b), (a, b)


def test_comparisons_with_constants(program):
    def expect(a):
        u = a & MASK
        bits = [a < -5, a >= 100, u < 7, u >= 70000, a > 32767, a < -32768, u <= 0xFFFF, a != 0]
        return sum(int(x) << k for k, x in enumerate(bits))

    for a in [s32(v) for v in values(4)] + [-6, -5, -4, 99, 100, 6, 7, 69999, 70000, 32767, 32768]:
        assert call(program, "compares_const", a) == expect(a), a


def test_shifts_and_extensions(program):
    for a in values(5):
        for n in (0, 1, 7, 16, 31):
            u = a & MASK
            want = ((u << n) ^ (u >> n) ^ (s32(u) >> n)) & MASK
            assert call(program, "shifts", a, n) == want
        b = a & 0xFF
        h = a & 0xFFFF
        want = (b - 256 * (b >> 7)) + b + (h - 65536 * (h >> 15)) + h
        assert s32(call(program, "extend", a)) == want


def test_square_root_and_recursion(program):
    rng = random.Random(6)
    for x in [0, 1, 2, 3, 4, 15, 16, 17, 0xFFFFFFFF] + [rng.getrandbits(32) for _ in range(50)]:
        assert call(program, "isqrt", x) == int(x**0.5) if x < 2**52 else True
    fib = [0, 1]
    while len(fib) < 25:
        fib.append(fib[-1] + fib[-2])
    assert [call(program, "fib", n) for n in range(20)] == fib[:20]


def test_sorting_an_array_in_ram(program):
    rng = random.Random(7)
    for n in (0, 1, 2, 10, 64):
        xs = [rng.randint(-1000, 1000) for _ in range(n)]
        m = harness.Memory(program, RAM)
        at = RAM.start + 0x2000
        m.write(at, b"".join((x & MASK).to_bytes(4, "little") for x in xs), width=4)
        call(program, "sort", at, n, memory=m)
        got = [s32(int.from_bytes(m.read(at + 4 * i, 4), "little")) for i in range(n)]
        assert got == sorted(xs)


def test_constant_tables_in_flash(program):
    words = [0x01020304, 0xDEADBEEF, 7, 0x80000000]
    halves = [1, 0xFFFF, 0x1234]
    for i in range(4):
        for j in range(3):
            assert call(program, "tables", i, j) == (words[i] + halves[j] + b"hello"[i]) & MASK


def test_structs_of_mixed_fields(program):
    m = harness.Memory(program, RAM)
    at = RAM.start + 0x2000
    call(program, "structs_fill", at, 5, memory=m)
    assert call(program, "structs_sum", at, 5, memory=m) == sum(
        ((i * 3) & 0xFF) + ((i * 1000) & 0xFFFF) + i * 100000 for i in range(5)
    )


def test_memset_and_memcpy_move_bytes_of_any_type(program):
    m = harness.Memory(program, RAM)
    at = RAM.start + 0x2000
    m.write(at, bytes(range(40)), width=4)
    assert call(program, "copy_then_sum", at, 40, memory=m) == sum(range(40))


def test_punning_is_caught(program):
    m = harness.Memory(program, RAM)
    at = RAM.start + 0x2000
    m.write(at, (0x11223344).to_bytes(4, "little"), width=4)
    with pytest.raises(harness.MixedWidth):
        call(program, "pun", at, memory=m)


def test_a_compile_error_says_what_gcc_said():
    with pytest.raises(gcc.CompileError, match="error"):
        gcc.compile({"bad.c": "int f(void) { return undefined_name; }\n"})


def test_neighbouring_fields_read_as_one_are_refused():
    """GCC would test both bytes with one wider load, at their big-endian places."""
    head = "struct s { int k; unsigned char a, b, c, d; };\n"
    with pytest.raises(gcc.CompileError, match="read as one"):
        gcc.compile({"merged.c": head + "int f(struct s *p) { return p->b || p->c; }\n"})
    gcc.compile({"apart.c": head + "int f(struct s *p) { return (p->b | p->c) != 0; }\n"})


def test_a_changed_dockerfile_is_another_image(tmp_path, monkeypatch):
    """What a compile runs in, and what its result is kept under, are both of the Dockerfile as it is now."""
    name = gcc.image()
    other = tmp_path / "Dockerfile"
    other.write_bytes(gcc.DOCKERFILE.read_bytes() + b"# changed\n")
    monkeypatch.setattr(gcc, "DOCKERFILE", other)
    asked = []

    def run(cmd, **_):
        asked.append(cmd)
        return gcc.subprocess.CompletedProcess(cmd, 0 if "build" in cmd else 1)

    monkeypatch.setattr(gcc.subprocess, "run", run)
    assert gcc.image() != name
    assert asked[1][:2] == ["docker", "build"] and asked[1][-1] == str(tmp_path)
