// The keyboard's backlight, as its firmware sets it (ms_qmk_light): the three letters the model finds likeliest next,
// brighter the likelier, every other letter dark; Tab while a suggestion waits to be kept; Enter while a message is
// held. On the page a letter or Tab shines in the model's pale light and a held Enter in the keyboard's colour.
import type { Keyboard } from "./keyboard";
import { keyFor } from "./keys";

export type Tone = "light" | "signal";

/** One lit key: which, in what colour, and how bright (0 to 1, as the LED's 0 to 255). */
export interface Lamp {
  index: number;
  tone: Tone;
  level: number;
}

const FLOOR = 48; // the firmware's floor, so an unlikely third choice stays visible
const SPAN = 255 - FLOOR;

/** What the backlight shows for the keyboard as it is now. */
export function backlight(keyboard: Keyboard): Lamp[] {
  const lamps: Lamp[] = keyboard
    .light()
    .map(({ letter, chance }) => ({ index: keyFor(letter), tone: "light" as const, level: (FLOOR + SPAN * Math.sqrt(chance)) / 255 }));
  if (keyboard.offering) lamps.push({ index: keyFor("tab"), tone: "light", level: 1 });
  if (keyboard.holding) lamps.push({ index: keyFor("enter"), tone: "signal", level: 1 });
  return lamps.filter((lamp) => lamp.index >= 0);
}
