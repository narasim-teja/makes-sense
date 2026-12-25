// The keyboard at work on the page: keys go in, kb_work runs between them, and what the keyboard decided and pressed
// comes out. One clock, in milliseconds, is the keyboard's `now`. While the page types itself or records, it is
// steady: every frame is 16 ms and the model takes steps at the chip's measured pace, so a frame is the same on every
// run. A visitor typing gets the real clock and as many steps as fit in a few milliseconds a frame.

import type { Field, Key, Keyboard, Trace } from "./keyboard";

export type By = "you" | "keyboard";

/** A key as the page takes it: a printable character, or one of the others. */
export type PageKey = { kind: "char"; char: string } | { kind: Key };

/** A key that went down: a character, or "backspace", "tab", "enter", "left" (Shift+Left) or "right". */
export interface Press {
  key: string;
  by: By;
}

export interface Listener {
  pressed(press: Press): void;
  /** `steps`: the model steps it took, a suggestion's from when typing had paused, any other's from the last key. */
  traced(trace: Trace, steps: number): void;
  changed(): void;
}

const FRAME_MS = 16;
const LIVE_BUDGET_MS = 4;
const IDLE_CALLS = 200; // calls in a row that take no model step: the keyboard has nothing left to do

export class Session {
  now = 0;
  /** The steady clock and the chip's pace, as against the real clock and the browser's. */
  steady: boolean;
  private allowance = 0;
  /** When the person last pressed a key, and whether typing has paused since (the keyboard's own pause). */
  private keyAt = 0;
  private paused = false;
  /** Model steps taken by then. */
  private stepsAtKey = 0;
  private stepsAtPause = 0;
  private readonly pauseMs: number;

  constructor(
    readonly keyboard: Keyboard,
    private readonly listener: Listener,
    private readonly msPerStep: number,
    steady: boolean,
  ) {
    this.steady = steady;
    this.pauseMs = keyboard.rules.pauseMs;
  }

  /** The person pressed a key now. */
  press(key: PageKey): void {
    // A fix decided ahead of its space is typed by the next piece of work: shown before this key, not mixed into it.
    this.follow(() => this.keyboard.work(this.now));
    const before = this.keyboard.field();
    const showing = this.keyboard.showing;
    this.listener.pressed({ key: key.kind === "char" ? key.char : key.kind, by: "you" });
    this.keyAt = this.now;
    this.paused = false;
    this.stepsAtKey = this.keyboard.steps;
    const passed = key.kind === "char" ? this.keyboard.char(key.char, this.now) : this.keyboard.key(key.kind, this.now);
    const after = this.keyboard.field();
    if (key.kind === "tab" && !passed) {
      if (showing) this.listener.pressed({ key: "right", by: "keyboard" });
      else this.typed(before, after);
    } else if (key.kind === "backspace" && !passed) {
      this.typed(before, after);
    } else if (showing && (key.kind === "enter" || key.kind === "enter-modified" || key.kind === "other")) {
      this.listener.pressed({ key: "backspace", by: "keyboard" });
    }
    this.drain();
    this.listener.changed();
  }

  /** Start again on an empty field. */
  reset(): void {
    this.keyboard.reset();
    this.keyboard.traces();
    this.listener.changed();
  }

  /** One animation frame, `realMs` after the last. */
  frame(realMs: number): void {
    this.follow(() => this.run(realMs));
  }

  /** Move the clock on and let the keyboard work for one frame. */
  private run(realMs: number): void {
    if (this.steady) {
      this.advance(FRAME_MS);
      this.allowance = Math.min(this.allowance + FRAME_MS / this.msPerStep, FRAME_MS / this.msPerStep);
      for (let idle = 0; this.allowance > 0 && idle < IDLE_CALLS; ) {
        const steps = this.keyboard.work(this.now);
        this.allowance -= steps;
        idle = steps ? 0 : idle + 1;
      }
    } else {
      this.advance(Math.round(Math.min(realMs, 100)));
      const until = performance.now() + LIVE_BUDGET_MS;
      for (let idle = 0; idle < IDLE_CALLS && performance.now() < until; ) {
        idle = this.keyboard.work(this.now) ? 0 : idle + 1;
      }
    }
  }

  private advance(ms: number): void {
    this.now += ms;
    if (this.paused || this.now - this.keyAt < this.pauseMs) return;
    this.paused = true;
    this.stepsAtPause = this.keyboard.steps;
  }

  /** Do `work`, then report what the keyboard decided and pressed in it. */
  private follow(work: () => void): void {
    const before = this.keyboard.field();
    work();
    const traces = this.drain();
    const fix = traces.find((trace) => trace.event === "fix");
    const after = this.keyboard.field();
    const moved = after.text !== before.text || after.selection !== before.selection;
    if (moved) this.typed(before, after, fix && fix.detail.indexOf(">") + 1);
    if (moved || traces.length) this.listener.changed();
  }

  /** The keys the keyboard pressed to turn `before` into `after`; `rub`: the Backspaces of a fix. */
  private typed(before: Field, after: Field, rub?: number): void {
    const old = before.text.slice(0, before.text.length - before.selection);
    let kept = 0;
    if (rub !== undefined) kept = old.length - rub;
    else while (kept < old.length && kept < after.text.length && old[kept] === after.text[kept]) kept++;
    const rubbed = before.selection && after.text.length < before.text.length ? 1 : old.length - kept;
    for (let i = 0; i < rubbed; i++) this.listener.pressed({ key: "backspace", by: "keyboard" });
    for (const char of after.text.slice(kept, after.text.length)) this.listener.pressed({ key: char, by: "keyboard" });
    for (let i = 0; i < after.selection; i++) this.listener.pressed({ key: "left", by: "keyboard" });
  }

  private drain(): Trace[] {
    const traces = this.keyboard.traces();
    for (const trace of traces) {
      this.listener.traced(trace, trace.steps - (trace.event === "suggest" ? this.stepsAtPause : this.stepsAtKey));
    }
    return traces;
  }
}
