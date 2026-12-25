// The flat part of the page: the line the computer got (a suggestion shown as the selection it is on screen), the
// messages sent before it, the keys the model expects next, what the keyboard decided last and why, and where the
// model looked. Plain DOM, so it stays sharp in a compressed video.

import { Attention } from "./attention";
import { $, element } from "./dom";
import { fact, looks, model, onChip, what, type Counts } from "./facts";
import type { Field, Lit, Scope, Trace } from "./keyboard";

const SENT = 2; // earlier messages shown above the line

export interface Rules {
  pauseMs: number;
  holdMs: number;
  fixAt: number;
}

const quote = (text: string) => `“${text.replace(/ /g, "␣")}”`;

/** A count of keystrokes with no needless decimals: "1 keystroke", "1.5 keystrokes", "3 keystrokes". */
function keystrokes(count: number): string {
  const shown = Math.round(count * 10) / 10;
  return `${shown} keystroke${shown === 1 ? "" : "s"}`;
}

export class View {
  /** A label for each layer of the model, first to last, for the scene to place. */
  readonly layers: HTMLElement[];
  private readonly attention: Attention | null;

  /** `attention`: whether this page draws where the model looks. */
  constructor(
    private readonly rules: Rules,
    counts: Counts,
    attention: boolean,
  ) {
    $("what").textContent = what;
    $("fact").textContent = fact(counts.layers);
    $("legend").textContent = model(counts);
    $("looks").textContent = looks(counts.layers);
    this.layers = Array.from({ length: counts.layers }, (_, layer) => element("p", "label callout", `Layer ${layer + 1}`));
    $("callouts").append(...this.layers);
    this.attention = attention ? new Attention(this.layers) : null;
  }

  /** The field: earlier messages, then the line with its selection; `holding`: Enter is held on it. */
  field(field: Field, holding: boolean): void {
    const lines = field.text.split("\n");
    const line = lines.pop()!;
    const start = field.text.length - line.length;
    const sent = $("sent");
    sent.textContent = "";
    for (const message of lines.slice(-SENT)) sent.append(element("p", "", message || " "));

    const got = $("got");
    got.textContent = "";
    const ghostFrom = line.length - field.selection;
    let run: HTMLElement | null = null;
    let kind = "";
    for (let i = 0; i < line.length; i++) {
      const next = i >= ghostFrom ? "ghost" : field.byKeyboard[start + i] ? "kb" : "you";
      if (next !== kind) {
        run = element("span", next);
        got.append(run);
        kind = next;
      }
      run!.textContent += line[i];
    }
    if (!field.selection) got.append(element("span", "caret"));
    const box = $("got-line");
    box.toggleAttribute("data-held", holding);
    box.querySelector(".held-tag")?.remove();
    if (holding) box.append(element("span", "held-tag", "held"));
    box.classList.remove("overflowing");
    box.classList.toggle("overflowing", box.scrollWidth > box.clientWidth);
  }

  /** The likeliest next letters. */
  light(lit: Lit[]): void {
    const next = $("next");
    next.textContent = "";
    for (const { letter, chance } of lit) {
      const key = element("span", "lit");
      key.style.setProperty("--chance", chance.toFixed(3));
      key.append(element("b", "", letter), element("span", "", chance < 0.005 ? "<1%" : `${Math.round(chance * 100)}%`));
      next.append(key);
    }
  }

  /** A decision the keyboard traced, and the model steps it took (session.ts, Listener). */
  traced(trace: Trace, steps: number): void {
    const { event, detail, a } = trace;
    const fixAt = `it fixes at ${Math.round(this.rules.fixAt * 100)}% or more`;
    const again = `Press Enter again within ${this.rules.holdMs / 1000} s to send it anyway.`;
    let said: string;
    let how = "";
    if (event === "suggest") {
      said = `Suggests ${quote(detail)}, typed and selected. Tab keeps it; any other key types over it.`;
      how =
        `Expected to save ${keystrokes(a / 100)}. Worked out in ${onChip(steps)}, ` +
        `once typing had paused for ${this.rules.pauseMs} ms.`;
    } else if (event === "fix" || event === "keep") {
      const [typed, best] = detail.split(">");
      if (event === "fix") said = `Fixed ${quote(typed)} to ${quote(best)}, ${a}% sure; ${fixAt}.`;
      else if (best === typed.toLowerCase()) said = `Kept ${quote(typed)}. No listed word beat keeping it (${a}%).`;
      else said = `Kept ${quote(typed)}. The best fix, ${quote(best)}, reached ${a}%; ${fixAt}.`;
      how = steps ? `Decided in ${onChip(steps)}, after the space.` : "Decided while the word was being typed, before its space.";
    } else if (event === "hold") {
      said =
        detail === "secret"
          ? `Enter held: this message has a secret in it. ${again}`
          : `Enter held: the guard scores this message ${a}% abusive. ${again}`;
    } else if (event === "send-anyway") {
      said = "Sent on the second Enter.";
    } else if (event === "send") {
      said = "Sent. Nothing in it needed holding.";
    } else {
      return;
    }
    $("verdict").textContent = said;
    $("how").textContent = how;
  }

  /** Where the model looked as it read the last typed character, or nothing. */
  scope(scope: Scope | null): void {
    this.attention?.show(scope);
  }

  /** Whose typing the line shows: the replay's, or the visitor's. */
  typist(replay: boolean): void {
    $("typist").textContent = replay ? "On screen (replay)" : "On screen";
  }

  hint(html: string): void {
    $("hint").innerHTML = html;
  }
}
