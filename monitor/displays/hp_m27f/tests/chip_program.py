"""The worlds' program on the emulator for tests: the shared program and the M27f's display as they are, with a model that costs little and a picture that only notes what
it is asked (light_model.c, seen_picture.c), in the chip's surroundings."""

from pathlib import Path

from mt9700 import riu, scaler
from scaler import Scaler
from tiles import ecosystem as eco
from tiles.chip import blob, header, plan
from tiles.chip import program as numbers

from hp_m27f import buttons, display, far, firmware, mailbox, stub

TESTS = Path(__file__).resolve().parent
HEAD = {n: display.PLAN["head"].at + 4 * k for k, n in enumerate(plan.WORLD_HEAD)}
PASS = 8  # ms: what the firmware's main loop takes between two far ticks (measured)


class Untagged(dict):
    """No store remembered by its width: eco_net.c copies flash to RAM by words and reads them as the bytes and halves they
    hold, which the chip's byte order makes right (test_chip_step.py runs the same without the harness's check)."""

    def __setitem__(self, at, tag):
        pass


def with_light_model(picture: str) -> far.Far:
    """The program with the light model and a picture of the tests' in the worlds' place (tiles/c/picture.h)."""
    c, h = far.sources()
    c = {n: x for n, x in c.items() if n not in (*header.PICTURE, "eco_net.c")}
    return far.built({**c, **{n: (TESTS / n).read_text() for n in ("light_model.c", picture)}}, h)


class Chip(Scaler):
    """The scaler's surroundings with registers and firmware RAM that hold what is written, and the blob in flash."""

    def __init__(self, image, flashed=None, garbage=None):
        """garbage: RAM nothing has written reads as noise from this seed, else as 0."""
        self.held = {}
        header = [blob.MAGIC, 0, 0, len(eco.BIOMES)]
        self.blob = flashed or b"".join(x.to_bytes(4, "little") for x in header)
        super().__init__(image, garbage=garbage)

    def io(self, a, w, v):
        select = riu.bus_address(scaler.SCALER_SELECT)
        off = a - display.BLOB_AT
        if v is None and 0 <= off < len(self.blob):
            return int.from_bytes(self.blob[off : off + w], "little")
        ours = select <= a < select + 0x200 or a == riu.bus_address(mailbox.COUNTER)
        if ours or a == firmware.MS_COUNTER or a < 0xA0000000:
            return super().io(a, w, v)
        if v is None:
            return int.from_bytes(bytes(self.held.get(a + i, 0) for i in range(w)), "little")
        self.held.update({a + i: (v >> 8 * i) & 0xFF for i in range(w)})
        return None

    def ask(self, name, arg=0):
        """A request; what it answers: cycles, sum."""
        at = self.m.program["far_answer"]
        self.m.write(at, bytes(8), width=4)
        self.call("program_request", numbers.OPS[name] | arg << 8)
        return self.word(at), self.word(at + 4)

    def far(self, name, cycles=0):
        """A request as the stub hands it to the image, with CYCLES in the mailbox; its answer."""
        for reg, half in zip(mailbox.CYCLES, (cycles & 0xFFFF, cycles >> 16), strict=True):
            self.io(riu.bus_address(reg), 2, half)
        self.call("far_main", far.REQUESTS[name])
        at = self.m.program["far_answer"]
        return self.word(at), self.word(at + 4)

    def tick(self, down=0, after=PASS):
        """A pass of the firmware's main loop, then the far tick with these buttons down."""
        self.ms += after
        poll = 0xFF & ~sum(buttons.KEY_BITS[k] for k in range(4) if down >> k & 1)
        self.m.write(stub.KEYS_AT + 4, bytes([poll]), width=1)
        self.call("program_tick")

    def head(self, name):
        return self.word(HEAD[name])

    def put(self, name, value):
        self.m.write(HEAD[name], value.to_bytes(4, "little"), width=4)

    def seen(self, name):
        return self.word(self.m.program[f"seen_{name}"])

    def report(self, name):
        return self.word(display.PLAN["report"].at + 4 * plan.REPORT.index(name))

    def run_for(self, ms, down=0):
        """The times at which steps were done in this many ms."""
        done, end, steps = [], self.ms + ms, self.head("STEPS")
        while self.ms < end:
            self.tick(down)
            if self.head("STEPS") != steps:
                steps = self.head("STEPS")
                done.append(self.ms)
        return done


def started(image, land=0):
    c = Chip(image)
    assert c.ask("START", land) == (0, 0)
    c.ask("RUN", 1)
    return c
