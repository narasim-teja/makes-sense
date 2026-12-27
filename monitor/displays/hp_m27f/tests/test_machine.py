"""tests/machine.py's machine is aeon.emulate's: the same code from the same RAM leaves the same registers and RAM."""

import machine
import numpy as np
import pytest
from aeon import gcc, harness

from hp_m27f import far

SOURCE = """
typedef unsigned u32; typedef int s32; typedef unsigned char u8; typedef signed char s8; typedef unsigned short u16; typedef short s16;
u32 out[64]; u8 bytes[32]; s8 small[32]; u16 halves[32]; s16 shorts[32];
static const u32 table[4] = {0x80000001u, 7, 0xFFFFFFFFu, 0x12345678u};
static u32 turn(u32 x) { x ^= x << 13; x ^= x >> 17; return x ^ x << 5; }
u32 run(u32 seed) {
    u32 x = seed, sum = 0;
    for (u32 k = 0; k < 400; k++) {
        x = turn(x);
        s32 a = (s32)x, b = (s32)turn(x ^ table[k & 3]);
        u32 n = x & 31;
        out[k & 63] += (u32)(a * b) ^ (u32)(a >> (b & 31)) ^ (x << (b & 31)) ^ (u32)(b >> 7) ^ ~x;
        bytes[n] = (u8)a, small[n] = (s8)b, halves[n] = (u16)b, shorts[n] = (s16)a;
        if (b) sum += (u32)(a / b) + x / ((u32)b | 1);
        if (a < b) sum ^= bytes[(n + 3) & 31]; else sum += (u32)small[(n + 5) & 31];
        if (x > (u32)b) sum -= halves[(n + 7) & 31]; else sum += (u32)shorts[(n + 9) & 31];
        if (a <= 100 && x != 5) sum = sum << 3 | sum >> 29;
        if (a > 1000 || x >= 0x90000000u) sum += 0x10203;
    }
    return sum;
}
"""


@pytest.fixture(scope="module")
def program():
    if not gcc.available() or not machine.available():
        pytest.skip("no compiler")
    return far.built(
        {"main.c": SOURCE.replace("run(", "far_main(") + "u32 far_answer[2];"}, {}
    ).program


@pytest.mark.parametrize("seed", [1, 0xDEADBEEF, 12345])
def test_both_machines_do_the_same(program, seed):
    fast = machine.Machine(program, 3, {})
    m = harness.Memory(program, range(machine.RAM_AT, machine.RAM_AT + 0xC000))
    want, slow = harness.call(m, "far_main", seed, stack=machine.STACK)
    assert fast.call("far_main", seed) == want
    a, b = program["__bss_start"], program["__bss_end"]
    assert fast.read(a, b - a) == m.read(a, b - a)
    assert int(fast.state["ran"]) == slow.steps
    assert (fast.state["r"][1:9] == np.array(slow.regs[1:9])).all()


def test_a_read_of_another_width_than_its_write_is_refused(program):
    code = "unsigned far_answer[2]; volatile unsigned w; unsigned far_main(void) { w = 5; return *(volatile unsigned char *)&w; }"
    p = far.built({"main.c": code}, {}).program
    with pytest.raises(AssertionError, match="another width"):
        machine.Machine(p, 1, {}).call("far_main")
