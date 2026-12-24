// Where the model looks: the last characters it read, and under them one row per layer. Each square is as bright as
// that layer's share of attention on the character above it while it read the newest one, averaged over its heads.
// The rows stand in the order of the boards under the keys, and pointing at a row marks its board's label.

import { $, element } from "./dom";
import type { Scope } from "./keyboard";

const SHOWN = 18; // the last characters drawn; shares further back are left out of the picture
const SPACE = "␣";
const START = "‹s›";

export class Attention {
  private readonly letters = element("div", "attention-row text-ink");
  private readonly rows: HTMLElement[];

  /** `labels`: each layer's label beside the boards, marked while its row is pointed at. */
  constructor(labels: HTMLElement[]) {
    this.rows = labels.map((label, layer) => {
      const row = element("div", "attention-row");
      row.dataset.layer = String(layer + 1);
      row.addEventListener("pointerenter", () => label.classList.add("chosen"));
      row.addEventListener("pointerleave", () => label.classList.remove("chosen"));
      return row;
    });
    $("attention").append(this.letters, ...this.rows);
  }

  /** The last typed character's read, or null for none. */
  show(scope: Scope | null): void {
    const chars = scope?.chars.slice(-SHOWN) ?? [];
    this.letters.replaceChildren(
      ...chars.map((char) =>
        element("span", char === null || char === " " ? "cell text-ink-soft" : "cell", char === null ? START : char === " " ? SPACE : char),
      ),
    );
    this.rows.forEach((row, layer) => {
      const shares = scope?.looks[layer].slice(-SHOWN) ?? [];
      row.replaceChildren(
        ...shares.map((share) => {
          const square = element("span", "cell share");
          // A square root, so the small shares a layer spreads around still show.
          square.style.setProperty("--level", Math.sqrt(share).toFixed(3));
          return square;
        }),
      );
    });
  }
}
