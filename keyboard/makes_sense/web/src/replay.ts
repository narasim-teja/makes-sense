// Typing that plays itself, for a visitor who has not typed yet or has no keyboard: a slip fixed at the space, a word
// finished with Tab, and a message holding a PIN held at Enter, then sent with a second Enter. It runs on the
// session's clock and goes through the same door as real keys, so what it shows is what typing shows.
import type { PageKey } from "./session";

type Step = { type: string } | { key: "tab" | "enter" } | { wait: number };

const SCRIPT: Step[] = [
  { type: "the keyboard fixes teh slips " },
  { wait: 1800 },
  { type: "and finishes words: see you tomorr" },
  { wait: 1800 },
  { key: "tab" },
  { wait: 2200 },
  { key: "enter" },
  { wait: 1400 },
  { type: "my pin is 4921" },
  { wait: 1200 },
  { key: "enter" },
  { wait: 2400 }, // inside the hold (KB_HOLD_MS, 3 s), so this Enter sends rather than holds again
  { key: "enter" },
];
const SCRIPT_END_MS = 4000; // the rest after the last key, before it plays again

/**
 * How long after the key before it the hand presses the `index`th character of `text`: an unhurried typist, slow
 * enough to read along, yet always under the keyboard's pause (KB_PAUSE_MS, 350 ms) inside a word, so it never offers
 * a suggestion the script did not ask for. A beat at a space, and a longer one after it for a fix to land first (a key
 * before it decides stops it).
 */
function gap(text: string, index: number): number {
  if (text[index - 1] === " ") return 330;
  return text[index] === " " ? 260 : 150 + ((index * 37) % 90);
}

export class Replay {
  running = false;
  private keys: { at: number; key: PageKey }[] = [];

  constructor(private readonly press: (key: PageKey) => void) {}

  /** Play from `now` (the session's clock), over and over until stopped. */
  start(now: number): void {
    this.running = true;
    this.keys = [];
    let at = now + 900;
    for (const step of SCRIPT) {
      if ("wait" in step) at += step.wait;
      else if ("key" in step) this.keys.push({ at: (at += 120), key: { kind: step.key } });
      else [...step.type].forEach((char, i) => this.keys.push({ at: (at += gap(step.type, i)), key: { kind: "char", char } }));
    }
  }

  stop(): void {
    this.running = false;
    this.keys = [];
  }

  /** Press every key due by `now`; start over after the last. */
  tick(now: number): void {
    while (this.running && this.keys.length && this.keys[0].at <= now) this.press(this.keys.shift()!.key);
    if (this.running && !this.keys.length) this.start(now + SCRIPT_END_MS);
  }
}
