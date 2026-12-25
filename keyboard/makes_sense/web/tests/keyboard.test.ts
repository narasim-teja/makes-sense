// The keyboard built for the browser against the same C built for this computer (host.py), and the page's own
// layers over it: the session's clock and what it reports, and the replay's script.
import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { chip } from "../src/facts";
import { Keyboard, type Key, type Packed, type Trace } from "../src/keyboard";
import { Replay } from "../src/replay";
import { Session, type Press } from "../src/session";

const PUBLIC = new URL("../public/", import.meta.url);
const ROOT = new URL("../../../", import.meta.url).pathname;
const file = (name: string) => new Uint8Array(readFileSync(new URL(name, PUBLIC)));
const packed: Packed = { wasm: file("keyboard.wasm"), model: file("model.bin"), words: file("words.bin"), guard: file("guard.bin") };

const KEY_MS = 120; // host.py's Desk: time between two keys
const SETTLE_CALLS = 20000; // host.py's: a model step is several calls

type Action = ["type", string] | ["key", Key] | ["settle", number];

/** host.py's Desk, driven over the wasm build: the same clock, the same calls. */
function desk(keyboard: Keyboard, actions: Action[]): [string, number][] {
  let now = 0;
  const work = () => {
    for (let i = 0; i < SETTLE_CALLS; i++) keyboard.work(now);
  };
  const seen: [string, number][] = [];
  for (const [action, argument] of actions) {
    if (action === "type") {
      for (const char of argument) {
        now += KEY_MS;
        keyboard.char(char, now);
        work(); // settle(0): two rounds at the same time
        work();
      }
    } else if (action === "key") {
      now += KEY_MS;
      keyboard.key(argument, now);
    } else {
      work();
      now += argument;
      work();
    }
    const field = keyboard.field();
    seen.push([field.text, field.selection]);
  }
  return seen;
}

const SCRIPTS: Action[][] = [
  [["type", "i think teh keybaord is fine "], ["settle", 1000]],
  [["type", "see you tomorr"], ["settle", 1000], ["key", "tab"], ["type", " then"], ["key", "enter"]],
  [["type", "can you send me the docu"], ["settle", 1000], ["type", "x"], ["key", "backspace"], ["settle", 1000]],
  [["type", "let me kno"], ["settle", 1000], ["key", "backspace"], ["key", "other"], ["type", " and becuase "]],
  [["type", "my pin is 4921"], ["key", "enter"], ["key", "enter"], ["type", "ok "], ["key", "enter"]],
  [["type", "have a good nig"], ["settle", 1000], ["key", "enter-modified"], ["key", "tab"], ["settle", 400]],
];

test("the wasm build's desk shows what host.py's does, action for action", () => {
  const request = JSON.stringify({
    model: new URL("model.bin", PUBLIC).pathname,
    words: new URL("words.bin", PUBLIC).pathname,
    guard: new URL("guard.bin", PUBLIC).pathname,
    scripts: SCRIPTS.map((script) => script.map(([action, argument]) => [action, action === "key" ? String(argument).replace("-", "_") : argument])),
  });
  const python = Bun.spawnSync([process.env.PYTHON ?? "python3", "-m", "makes_sense.web.tests.transcripts"], {
    cwd: ROOT,
    stdin: new TextEncoder().encode(request),
  });
  if (python.exitCode) throw new Error(python.stderr.toString());
  const expected = JSON.parse(python.stdout.toString()) as [string, number][][];
  const keyboard = new Keyboard(packed);
  SCRIPTS.forEach((script, i) => {
    keyboard.reset();
    expect(desk(keyboard, script)).toEqual(expected[i]);
  });
  // Not a vacuous match: the scripts show a fix, a suggestion and a held Enter.
  expect(expected[0].at(-1)![0]).toBe("i think the keyboard is fine ");
  expect(expected[1][1]).toEqual(["see you tomorrow", 2]);
  expect(expected[4][1][0]).toBe("my pin is 4921");
  expect(expected[4][2][0]).toBe("my pin is 4921\n");
});

test("the keyboard opens the real packed inputs and hands over the model's shape and weights", () => {
  const keyboard = new Keyboard(packed);
  // The symbols are the engine's own number, held to the packed model's (byte 4 of its header).
  expect(keyboard.shape).toEqual({ symbols: packed.model[4], layers: 5, width: 24, heads: 4 });
  const weights = keyboard.layerWeights();
  expect(weights.map((layer) => layer.length)).toEqual(Array(5).fill(4 * 24 * 24 + 3 * 24 * 64));
  for (const layer of weights) expect(new Set(layer).size).toBeGreaterThan(50);
  expect(weights[0]).not.toEqual(weights[1]);
  expect(keyboard.symbolWeights().length).toBe(packed.model[4] * 24);
  expect(keyboard.rules).toEqual({ pauseMs: 350, holdMs: 3000, fixAt: expect.closeTo(0.9, 6) });
});

test("the page's parameter count is every number of the packed model, the norms included", () => {
  const keyboard = new Keyboard(packed);
  const { layers, width } = keyboard.shape;
  const drawn = keyboard.layerWeights().reduce((sum, layer) => sum + layer.length, 0);
  const symbols = keyboard.symbolWeights().length;
  const norms = (2 * layers + 1) * width;
  // MKS1: a 16-byte header, then each table's 4-byte step and its signed bytes: the symbols, nine per layer, the
  // final norm.
  const tables = 1 + 9 * layers + 1;
  expect(drawn + symbols + norms).toBe(packed.model.length - 16 - 4 * tables);
  expect([drawn, symbols, norms, drawn + symbols + norms]).toEqual([34560, 1032, 264, 35856]);
});

test("a typo and a space are fixed, and the trace says how sure it was", () => {
  const keyboard = new Keyboard(packed);
  desk(keyboard, [["type", "the keybaord "]]);
  expect(keyboard.field().text).toBe("the keyboard ");
  expect(keyboard.field().byKeyboard.slice(4)).toEqual(new Uint8Array([1, 1, 1, 1, 1, 1, 1, 1, 1]));
  const fix = keyboard.traces().find((trace) => trace.event === "fix")!;
  expect(fix.detail).toBe("keybaord>keyboard");
  expect(fix.a).toBeGreaterThanOrEqual(90);
});

test("Enter on a message with a secret is held once, with the reason, and a second Enter sends it", () => {
  const keyboard = new Keyboard(packed);
  let now = 0;
  for (const char of "my pin is 4921") keyboard.char(char, (now += 100));
  expect(keyboard.key("enter", (now += 100))).toBe(false);
  expect(keyboard.holding).toBe(true);
  expect(keyboard.traces().find((trace) => trace.event === "hold")?.detail).toBe("secret");
  expect(keyboard.key("enter", (now += 500))).toBe(true);
  expect(keyboard.traces().some((trace) => trace.event === "send-anyway")).toBe(true);
  expect(keyboard.field().text).toBe("my pin is 4921\n");
});

test("the scope holds the last typed character's read, not a look-ahead past it", () => {
  const keyboard = new Keyboard(packed);
  desk(keyboard, [["type", "see you tomorr"], ["settle", 1000]]);
  expect(keyboard.field().selection).toBe(2); // the suggestion stepped past the typed text, and took it back
  const scope = keyboard.scope()!;
  expect(scope.chars.join("")).toBe("see you tomorr");
  expect(scope.chars[0]).toBeNull(); // the start of text
  expect(scope.looks).toHaveLength(5);
  for (const shares of scope.looks) {
    expect(shares).toHaveLength(15);
    expect(shares.reduce((sum, share) => sum + share, 0)).toBeCloseTo(1, 4);
  }
  for (const kept of scope.kept) {
    expect(kept).toHaveLength(48);
    expect(kept.some((value) => value !== 0)).toBe(true);
  }
  const before = JSON.stringify(scope);
  keyboard.char("o", 5000);
  for (let i = 0; i < SETTLE_CALLS; i++) keyboard.work(5000);
  expect(keyboard.scope()!.chars.join("")).toBe("see you tomorro");
  expect(JSON.stringify(keyboard.scope())).not.toBe(before);
  keyboard.key("enter", 5100);
  expect(keyboard.scope()).toBeNull();
});

test("a suggestion's steps are those taken once typing had paused, not the word scored while it waited", () => {
  const keyboard = new Keyboard(packed);
  const { pauseMs } = keyboard.rules;
  let suggested: { trace: Trace; steps: number } | undefined;
  const session = new Session(
    keyboard,
    {
      pressed: () => {},
      traced: (trace, steps) => {
        if (trace.event === "suggest") suggested = { trace, steps };
      },
      changed: () => {},
    },
    chip.ms_per_step,
    true,
  );
  for (const char of "can you send me the docu") {
    for (let i = 0; i < 8; i++) session.frame(16); // 128 ms a key: no pause inside the text
    session.press({ kind: "char", char });
  }
  const keyAt = session.now;
  const started = keyboard.steps;
  let waited = 0;
  while (!suggested && session.now < keyAt + 5000) {
    session.frame(16);
    if (session.now - keyAt < pauseMs) waited = keyboard.steps - started;
  }
  expect(waited).toBeGreaterThan(5); // while it waited, "docu" was scored ahead of its space
  const { trace, steps } = suggested!;
  expect(steps).toBe(trace.steps - started - waited);
  // The keyboard's own clock agrees: at the chip's pace the steps fill the time from the pause to the suggestion.
  expect(Math.abs(steps * chip.ms_per_step - (trace.b - pauseMs))).toBeLessThanOrEqual(2 * 16);
});

test("the replay fixes a slip, finishes a word with Tab, and has its PIN held once before it sends", () => {
  const keyboard = new Keyboard(packed);
  const traces: Trace[] = [];
  const presses: Press[] = [];
  const session = new Session(
    keyboard,
    { pressed: (press) => presses.push(press), traced: (trace) => traces.push(trace), changed: () => {} },
    chip.ms_per_step,
    true,
  );
  const replay = new Replay((key) => session.press(key));
  replay.start(session.now);
  // A minute of 16 ms frames: far past the script's end, only so a replay that never sends cannot loop forever.
  for (let frame = 0; frame < 60_000 / 16 && !traces.some((trace) => trace.event === "send-anyway"); frame++) {
    replay.tick(session.now);
    session.frame(16);
  }
  const events = traces.map((trace) => trace.event);
  const fix = traces.find((trace) => trace.event === "fix")!;
  expect(fix.detail).toBe("teh>the");
  expect(traces.find((trace) => trace.event === "suggest")?.detail).toBe("ow ");
  expect(events).toContain("hold");
  expect(events).toContain("send-anyway");
  expect(keyboard.field().text).toBe("the keyboard fixes the slips and finishes words: see you tomorrow \nmy pin is 4921\n");
  expect(presses.some((press) => press.by === "keyboard" && press.key === "right")).toBe(true);
  expect(fix.b).toBe(0); // at this typing speed and the chip's pace, the fix is decided before its space comes
  expect(session.now % 16).toBe(0);
});
